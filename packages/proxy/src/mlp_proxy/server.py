import json
import os
from functools import cache

import httpx2 as httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from mlp_core import config
from mlp_proxy import routing
from mlp_proxy.endpoint_harnesses import endpoint_harnesses
from mlp_proxy.harnessed_answer import CHAT_PATH, harnessed_response
from mlp_proxy.request_trace import RequestTrace
from mlp_proxy.routing import Candidate, Decision, NoCandidate

app = FastAPI(title="Endpoint Proxy")
# No timeout, as a long answer streams for as long as vLLM generates it.
client = httpx.AsyncClient(timeout=None)


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"])
async def proxy(path: str, request: Request) -> Response:
    """vLLM's answer, with the Endpoint's Harnesses run around its model; a chat or completion
    request's is recorded in its Request Trace. The Router's go to the Endpoint it picks."""
    # Where it goes and which experiment traces it, as the Endpoint or Router Key check said.
    upstream = request.headers.get(config.PROXY_UPSTREAM_HEADER)
    experiment_id = request.headers.get(config.PROXY_EXPERIMENT_HEADER)
    if upstream == config.PROXY_ROUTED:
        return await routed_response(path, request)
    if not upstream or not experiment_id:
        detail = "Only Endpoint routes reach the Endpoint Proxy, through the Endpoint Key check"
        return JSONResponse({"detail": detail}, status_code=502)
    source = request.headers.get(config.PROXY_SOURCE_HEADER)
    harnesses = request.headers.get(config.PROXY_HARNESSES_HEADER)
    body = await request.body()
    return await endpoint_response(path, request, body, upstream, experiment_id, harnesses, source)


async def routed_response(path: str, request: Request) -> Response:
    """The answer of the best fitting running Endpoint, as if the client had called it, naming
    the candidates and the reason in a header."""
    # 1. Only chats are routed.
    if request.method != "POST" or f"/{path}" != CHAT_PATH:
        return router_error(404, "The Router answers chat completions only")
    try:
        chat = json.loads(await request.body())
    except ValueError:
        return router_error(400, "The request is no JSON")

    # 2. The candidates to try, best first.
    try:
        decision = await routing.routed_decision(
            chat, await routing.current_router(), routing.ask_decision_model
        )
    except NoCandidate as missing:
        return router_error(404, str(missing))
    except httpx.HTTPError:
        return router_error(502, "The Router can't read the running Endpoints")

    # 3. Each in turn, as a request to it under its own name, until one answers.
    forwarded = {key: value for key, value in chat.items() if key != "allowed_endpoints"}
    for candidate in decision.ranked:
        body = json.dumps({**forwarded, "model": candidate.name}).encode()
        response = await endpoint_response(
            path,
            request,
            body,
            candidate.upstream,
            candidate.experiment,
            candidate.harnesses,
            "router",
            (decision, candidate),
        )
        # Only the proxy's own 502 says it didn't answer; anything else is its answer.
        if response.status_code != 502 or isinstance(response, StreamingResponse):
            break
    response.headers[config.ROUTER_DECISION_HEADER] = json.dumps(
        decision_outputs(decision, candidate) | {"candidates": decision.candidates}
    )
    return response


def router_error(status: int, message: str) -> JSONResponse:
    error = {"message": message, "type": "invalid_request_error", "code": status}
    return JSONResponse({"error": error}, status)


def decision_outputs(decision: Decision, chosen: Candidate) -> dict:
    return {"fitting": decision.fitting, "chosen": chosen.name, "reason": decision.reason}


async def endpoint_response(
    path: str,
    request: Request,
    body: bytes,
    upstream: str,
    experiment_id: str,
    harnesses: str | None,
    source: str | None,
    routed: tuple[Decision, Candidate] | None = None,
) -> Response:
    """The Endpoint's answer, as its Endpoint Key check routes it; a routed one's trace holds the
    Router's decision."""
    # 1. What runs around the model; a chat gets the Endpoint's system prompt first.
    headers = {
        key: value
        for key, value in request.headers.items()
        if key.lower() not in config.PROXY_DROPPED_REQUEST_HEADERS
    }
    traced = request.method == "POST" and f"/{path}" in config.PROXY_TRACED_PATHS
    endpoint = endpoint_harnesses(harnesses)
    if traced and endpoint and endpoint.system_prompt and f"/{path}" == CHAT_PATH:
        body = with_system_prompt(body, endpoint.system_prompt)
    upstream_request = client.build_request(
        request.method,
        f"{upstream}/{path}",
        params=request.query_params,
        headers=headers,
        content=body,
    )

    # 2. Chat and completion requests are traced under the trace's root span, which vLLM's own
    # spans join through `traceparent`; while MLflow is unreachable, nothing is.
    record, trace_id = None, {}
    if traced and experiment_id != config.PROXY_UNTRACED:
        span = tracer(experiment_id).start_span(config.REQUEST_TRACE_ROOT_SPAN)
        TraceContextTextMapPropagator().inject(
            upstream_request.headers, trace.set_span_in_context(span)
        )
        record = RequestTrace(span, body, source)
        trace_id = {config.TRACE_ID_HEADER: record.trace_id}
        if routed:
            record_decision(tracer(experiment_id), span, *routed)

    # 3. An Endpoint with Harnesses or Documents answers through them.
    if traced and endpoint and (endpoint.harnesses or endpoint.documents_version):
        try:
            harnessed = json.loads(body)
        except ValueError:
            return JSONResponse({"detail": "The request is no JSON"}, 400, headers=trace_id)
        trace_headers = {"traceparent": upstream_request.headers["traceparent"]} if record else {}
        return await harnessed_response(
            f"/{path}", harnessed, endpoint, upstream, record, trace_headers, trace_id
        )

    # 4. The rest straight to vLLM and back.
    try:
        answer = await client.send(upstream_request, stream=True)
    except httpx.HTTPError as error:
        if record:
            record.finish(502, f"vLLM did not answer: {error}")
        return JSONResponse({"detail": "The Endpoint did not answer"}, 502, headers=trace_id)
    return streamed(answer, record, trace_id)


def record_decision(tracer: trace.Tracer, root: trace.Span, decision: Decision, chosen) -> None:
    """The Router's decision as a span inside the request's trace."""
    span = tracer.start_span(config.ROUTER_DECISION_SPAN, trace.set_span_in_context(root))
    span.set_attributes(
        {
            config.MLFLOW_SPAN_TYPE: json.dumps("CHAIN"),
            config.MLFLOW_SPAN_INPUTS: json.dumps({"candidates": decision.candidates}),
            config.MLFLOW_SPAN_OUTPUTS: json.dumps(decision_outputs(decision, chosen)),
        }
    )
    span.end()


def with_system_prompt(body: bytes, system_prompt: str) -> bytes:
    """The chat request with the system prompt first, before its own; else the body as it is."""
    try:
        request = json.loads(body)
        messages = list(request["messages"])
    except (ValueError, KeyError, TypeError):
        return body
    # One system message, as some chat templates take no second one.
    if messages and messages[0].get("role") == "system" and isinstance(messages[0]["content"], str):
        content = f"{system_prompt}\n\n{messages[0]['content']}"
        messages[0] = {**messages[0], "content": content}
    else:
        messages.insert(0, {"role": "system", "content": system_prompt})
    return json.dumps({**request, "messages": messages}).encode()


def streamed(
    answer: httpx.Response, record: RequestTrace | None = None, headers: dict | None = None
) -> StreamingResponse:
    """vLLM's answer, streamed to the client as it arrives, and recorded once it ended."""

    async def chunks():
        try:
            async for chunk in answer.aiter_raw():
                if record:
                    record.add(chunk)
                yield chunk
        finally:
            await answer.aclose()
            if record:
                record.finish(answer.status_code)

    kept = {
        key: value
        for key, value in answer.headers.items()
        if key.lower() not in config.PROXY_DROPPED_RESPONSE_HEADERS
    }
    return StreamingResponse(chunks(), answer.status_code, headers={**kept, **(headers or {})})


# One exporter per experiment, as MLflow takes the experiment from the export's header; the span
# processor exports in the background, so tracing never delays or fails an answer.
@cache
def tracer(experiment_id: str) -> trace.Tracer:
    exporter = OTLPSpanExporter(
        endpoint=f"{os.environ['MLFLOW_URL']}{config.REQUEST_TRACES_PATH}",
        headers={config.REQUEST_TRACES_EXPERIMENT_HEADER: experiment_id},
    )
    provider = TracerProvider(resource=Resource({"service.name": "endpoint-proxy"}))
    provider.add_span_processor(BatchSpanProcessor(exporter))
    return provider.get_tracer(__name__)
