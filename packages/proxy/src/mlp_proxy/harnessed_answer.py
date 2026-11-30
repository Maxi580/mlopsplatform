import asyncio
import json
import logging
import time
import uuid

import httpx2 as httpx
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic_ai import ModelHTTPError

from mlp_core import config
from mlp_proxy.checks import Blocked, Rejected, StreamChecks, checked_whole
from mlp_proxy.documents import with_documents
from mlp_proxy.endpoint_harnesses import EndpointHarnesses
from mlp_proxy.harness_calls import HarnessCalls
from mlp_proxy.request_trace import RequestTrace
from mlp_proxy.tool_loop import HarnessLimitHit, chat_answer

logger = logging.getLogger(__name__)
# Completion requests, which have no tool loop.
vllm = httpx.AsyncClient(timeout=None)
CHAT_PATH = "/v1/chat/completions"
# The answers being made, held so none is garbage-collected while it runs.
running: set[asyncio.Task] = set()
DONE = b"data: [DONE]\n\n"


class ClientToolClash(Exception):
    """The client offers a tool under a Harness tool's name."""


class VllmRefused(Exception):
    def __init__(self, status: int, body: dict):
        super().__init__(status)
        self.status, self.body = status, body


async def harnessed_response(
    path: str,
    request: dict,
    endpoint: EndpointHarnesses,
    upstream: str,
    record: RequestTrace | None,
    trace_headers: dict,
    headers: dict,
) -> Response:
    """The answer with the Endpoint's Harnesses run around its model, whole or streamed."""
    # 1. A task of its own runs the Harnesses and the model and sends the answer's parts.
    parts: asyncio.Queue = asyncio.Queue()
    run = answer_parts(path, request, endpoint, upstream, record, trace_headers, parts.put_nowait)
    task = asyncio.get_running_loop().create_task(run)
    running.add(task)
    task.add_done_callback(running.discard)

    # 2. Until the answer starts, or the whole answer for a client that doesn't stream; warnings
    # so far go into the header.
    warnings, streaming = [], bool(request.get("stream"))
    while (part := await parts.get())[0] == "warning" or (
        not streaming and part[0] in ("step", "text")
    ):
        if part[0] == "warning":
            warnings.append(part[1])
    if warnings:
        headers = {**headers, config.HARNESS_WARNING_HEADER: header_value(warnings)}
    if part[0] == "error":
        return JSONResponse(part[2], part[1], headers=headers)
    if part[0] == "answer":
        return JSONResponse(part[1], headers=headers)

    # 3. The rest as server-sent events, as vLLM would stream them, with the steps between.
    events = sse(part, parts, path == CHAT_PATH, request.get("model"))
    return StreamingResponse(events, headers=headers, media_type="text/event-stream")


async def answer_parts(path, request, endpoint, upstream, record, trace_headers, send) -> None:
    """Sends each warning, step and checked text as it comes, then the answer or an error."""
    trace_id = record.trace_id if record else None
    # The steps go into the trace too, capped, as the answer alone doesn't show how it was found.
    steps = []

    def send_part(part: tuple) -> None:
        if part[0] == "step":
            step = part[1]
            if "content" in step:
                step = {**step, "content": step["content"][: config.HARNESS_OUTPUT_LIMIT]}
            steps.append(step)
        send(part)

    async with HarnessCalls(
        endpoint, trace_id, lambda warning: send(("warning", warning))
    ) as calls:
        status, body = 200, None
        try:
            body = await checked_answer(
                path, request, endpoint, calls, upstream, trace_headers, send_part
            )
        except Blocked as blocked:
            calls.worsen("blocked")
            message = f"Harness {blocked.harness} blocked the answer: {blocked.reason}"
            error = {"type": "harness_block", "harness": blocked.harness, "message": message}
            status, body = 422, {"error": {**error, "code": 422}}
        except HarnessLimitHit as hit:
            status, body = 422, {"error": hit.error}
        except ClientToolClash as clash:
            status, body = 400, {"error": {"type": "invalid_request_error", "message": str(clash)}}
        except (ModelHTTPError, VllmRefused) as refused:
            found = refused.body if isinstance(refused.body, dict) else {"message": refused.body}
            status = getattr(refused, "status_code", None) or refused.status
            body = found if "error" in found else {"error": found}
        except Exception:
            logger.exception("Answering with Harnesses failed")
            status, body = 502, {"error": {"message": "The Endpoint did not answer"}}
        if record:
            record.add(json.dumps(body).encode())
            tags = {config.HARNESS_STATUS_TAG: calls.status}
            record.finish(status, tags=tags, steps=steps)
        send(("answer", body) if status == 200 else ("error", status, body))


async def checked_answer(path, request, endpoint, calls, upstream, trace_headers, send) -> dict:
    """The model's answer as every check passed it; its text goes out through the stream checks."""
    whole, retries = endpoint.checks("whole"), {}
    request, document_tools = await with_documents(path == CHAT_PATH, request, endpoint, upstream)
    reserved = {tool.name for tool in document_tools}
    while True:
        # 1. Every `prepare`, seeing the tools the model may call.
        prepared = await prepared_request(request, endpoint, calls, retries, reserved)

        # 2. The answer; without `whole` checks its text goes out while the model writes it.
        windows = StreamChecks(endpoint.checks("stream"), calls, lambda text: send(("text", text)))
        send_text = None if whole else windows.add
        if path == CHAT_PATH:
            answer = await chat_answer(
                prepared,
                endpoint,
                calls,
                upstream,
                trace_headers,
                send_text,
                lambda found: send(("step", found)),
                document_tools,
            )
        else:
            answer = await completion(prepared, upstream, trace_headers)
            if send_text:
                await send_text(answer_text(answer))
        text = answer_text(answer)

        # 3. The `whole` checks, unless it calls the client's tools; a Retry answers again.
        if whole and text and not answer["choices"][0].get("message", {}).get("tool_calls"):
            checked = await checked_whole(whole, text, calls, retries)
            if isinstance(checked, Rejected):
                harness = checked.harness
                if retries.get(harness.name, 0) < harness.max_retries:
                    retries[harness.name] = retries.get(harness.name, 0) + 1
                    calls.worsen("retried")
                    request = with_rejection(request, text, checked.error, path)
                    continue
                calls.warn(harness.name, "retries ran out; the last answer stays")
                calls.worsen("retries_exhausted")
                checked = text
            await windows.add(checked)
        await windows.finish()
        return with_text(answer, windows.text, path)


async def prepared_request(request, endpoint, calls, retries, reserved: set[str]) -> dict:
    """The request as every `prepare` returned it, in order; a failed one is skipped.
    ClientToolClash for a client tool under a Harness tool's or a file tool's name."""
    # The Harness tools are in `tools` while `prepare` runs; the tool loop adds them itself.
    harness_tools = [
        {"type": "function", "function": tool_definition(tool)}
        for harness in endpoint.harnesses
        for function in harness.functions_of("tool")
        if (tool := calls.tools.get(f"{harness.name}.{function}"))
    ]
    names = {tool["function"]["name"] for tool in harness_tools}
    offered = {tool["function"]["name"] for tool in request.get("tools") or []}
    clashing = (names | reserved) & offered
    if clashing:
        raise ClientToolClash(f"The client's tool {', '.join(clashing)} has a Harness tool's name")
    if harness_tools and "messages" in request:
        request = {**request, "tools": [*(request.get("tools") or []), *harness_tools]}
    for harness in endpoint.harnesses:
        for function in harness.functions_of("prepare"):
            arguments = {"request": request}
            answer = await calls.call(
                harness.name, function, "prepare", arguments, retries.get(harness.name, 0)
            )
            if "error" in answer:
                calls.skip(harness.name, f"{function} failed: {answer['error']}")
            else:
                request = answer["result"]
    tools = [tool for tool in request.get("tools") or [] if tool["function"]["name"] not in names]
    return (
        {**request, "tools": tools} if tools else {k: v for k, v in request.items() if k != "tools"}
    )


def tool_definition(tool) -> dict:
    """An MCP tool as the model sees it, under the function's own name."""
    name = tool.name.partition(".")[2]
    return {"name": name, "description": tool.description, "parameters": tool.input_schema}


async def completion(request: dict, upstream: str, trace_headers: dict) -> dict:
    """vLLM's whole completion; VllmRefused with its error."""
    body = {**request, "stream": False}
    body.pop("stream_options", None)
    answer = await vllm.post(f"{upstream}/v1/completions", json=body, headers=trace_headers)
    if answer.is_error:
        raise VllmRefused(answer.status_code, answer.json())
    return answer.json()


def with_rejection(request: dict, text: str, error: str, path: str) -> dict:
    """The request with the rejected answer and why, so the model answers again."""
    rejection = config.HARNESS_RETRY_MESSAGE.format(error=error)
    if path == CHAT_PATH:
        answered = [{"role": "assistant", "content": text}, {"role": "user", "content": rejection}]
        return {**request, "messages": [*request["messages"], *answered]}
    return {**request, "prompt": f"{request['prompt']}{text}\n\n{rejection}\n\n"}


def answer_text(answer: dict) -> str:
    choice = answer["choices"][0]
    return choice["message"].get("content") or "" if "message" in choice else choice["text"]


def with_text(answer: dict, text: str, path: str) -> dict:
    choice = dict(answer["choices"][0])
    if path == CHAT_PATH:
        choice["message"] = {**choice["message"], "content": text}
    else:
        choice["text"] = text
    return {**answer, "choices": [choice]}


async def sse(part: tuple, parts: asyncio.Queue, chat: bool, model: str | None):
    """Server-sent events as vLLM streams them, all one ID; steps and warnings between them have
    empty `choices`, so ordinary clients pass over them."""
    common = {
        "id": f"{'chatcmpl' if chat else 'cmpl'}-{uuid.uuid4().hex}",
        "object": "chat.completion.chunk" if chat else "text_completion",
        "created": int(time.time()),
        "model": model,
    }

    def chunk(text: str = "", **extra) -> dict:
        choice = {"index": 0, **({"delta": {"content": text}} if chat else {"text": text})}
        return {**common, "choices": [choice] if text else [], **extra}

    while True:
        kind = part[0]
        if kind == "warning":
            yield event("warning", chunk(mlp_warning=part[1]))
        elif kind == "step":
            yield event(part[1]["type"], chunk(mlp_step=part[1]))
        elif kind == "text":
            yield event(None, chunk(part[1]))
        elif kind == "error":
            yield event(None, part[2]) + DONE
            return
        else:
            yield event(None, {**common, "choices": [last_choice(part[1], chat)]})
            yield event(None, chunk(usage=part[1].get("usage"))) + DONE
            return
        part = await parts.get()


def last_choice(answer: dict, chat: bool) -> dict:
    """The stream's last choice: why it finished, with a chat's tool calls for the client."""
    [choice] = answer["choices"]
    last = {"index": 0, "finish_reason": choice.get("finish_reason")}
    if not chat:
        return {**last, "text": ""}
    calls = choice["message"].get("tool_calls") or []
    delta = {"tool_calls": [{"index": index, **call} for index, call in enumerate(calls)]}
    return {**last, "delta": delta if calls else {}}


def event(name: str | None, data: dict) -> bytes:
    prefix = f"event: {name}\n" if name else ""
    return f"{prefix}data: {json.dumps(data)}\n\n".encode()


def header_value(warnings: list[str]) -> str:
    """The warnings on one ASCII line, as HTTP headers hold them."""
    return " | ".join(" ".join(w.split()) for w in warnings).encode("ascii", "replace").decode()
