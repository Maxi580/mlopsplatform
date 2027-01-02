from datetime import UTC, datetime
from typing import Annotated, Literal
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from mlp_api.serving.endpoints.environment import endpoint_service_url
from mlp_api.serving.endpoints.keys import endpoint_opened_by, refresh_endpoint_key
from mlp_api.serving.endpoints.lifecycle import (
    EndpointConflict,
    delete_endpoint,
    endpoint_summary,
    find_endpoint,
    list_endpoints,
    preview_endpoint,
    restart_endpoint,
    set_endpoint_harnesses,
    start_endpoint,
    stop_endpoint,
    traces_experiment_id,
)
from mlp_api.serving.endpoints.profile import EndpointProfile, set_endpoint_profile
from mlp_api.serving.endpoints.request_traces import (
    RequestFilters,
    endpoint_request,
    endpoint_requests,
    record_feedback,
)
from mlp_api.serving.endpoints.stats import endpoint_stats_summary, fetch_endpoint_stats
from mlp_api.serving.endpoints.stats_history import endpoint_history
from mlp_api.serving.harnesses.endpoint_harnesses import proxy_harnesses_header
from mlp_api.serving.judge.judging import Judging, set_endpoint_judging
from mlp_core import api_paths, config
from mlp_core.endpoint_spec import EndpointName, EndpointSpec, HarnessOptions

router = APIRouter()


class EndpointStart(EndpointSpec, EndpointProfile):
    name: EndpointName


class EndpointRestart(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Left out, the stored one stays.
    gpu_memory_utilization: float | None = Field(None, gt=0, le=1)


@router.get(api_paths.ENDPOINTS)
def endpoints(request: Request) -> list[dict]:
    state = request.app.state
    listed = list_endpoints(state.engine, state.model_servers.environment.domain)
    running = [found["name"] for found in listed if found["status"] == "running"]
    stats = fetch_endpoint_stats(state.model_servers, running)
    for found in listed:
        read = stats.get(found["name"]) if found["status"] == "running" else None
        found["stats"] = endpoint_stats_summary(read)
    return listed


@router.get(api_paths.ENDPOINT_STATS)
def stats(name: str, request: Request) -> dict:
    found = find_endpoint(request.app.state.engine, name)
    if found is None:
        raise HTTPException(404, f"No Endpoint {name}")
    if found.status != "running":
        detail = f"Endpoint {name} is {found.status}; it has stats once vLLM is ready"
        raise HTTPException(409, detail)
    read = fetch_endpoint_stats(request.app.state.model_servers, [name])[name]
    if read is None:
        raise HTTPException(502, f"Endpoint {name} did not answer with its metrics")
    return read


# Stopped Endpoints have their history too.
@router.get(api_paths.ENDPOINT_HISTORY)
def history(name: str, request: Request, span: str = "live") -> dict:
    if span not in config.ENDPOINT_HISTORY_SPANS:
        raise HTTPException(422, f"span is one of {', '.join(config.ENDPOINT_HISTORY_SPANS)}")
    if find_endpoint(request.app.state.engine, name) is None:
        raise HTTPException(404, f"No Endpoint {name}")
    return endpoint_history(request.app.state.model_registry, name, span, datetime.now(UTC))


# Plain text, so the Web UI can just link it; read from its pod, so with no pod there is no log.
@router.get(api_paths.ENDPOINT_LOG)
def log(name: str, request: Request) -> Response:
    state = request.app.state
    content = state.model_servers.endpoint_logs(name) if find_endpoint(state.engine, name) else ""
    if not content:
        raise HTTPException(404, f"Endpoint {name} has no log")
    return Response(content, media_type="text/plain")


# Stopped Endpoints have their Request Traces too.
@router.get(api_paths.ENDPOINT_REQUESTS)
def requests(name: str, request: Request, filters: Annotated[RequestFilters, Query()]) -> dict:
    if find_endpoint(request.app.state.engine, name) is None:
        raise HTTPException(404, f"No Endpoint {name}")
    return endpoint_requests(request.app.state.model_registry, name, filters)


@router.get(api_paths.ENDPOINT_REQUEST)
def request_trace(name: str, trace_id: str, request: Request) -> dict:
    try:
        return endpoint_request(request.app.state.model_registry, name, trace_id)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None


def refuse_platform_endpoints(name: str) -> None:
    """409 for the Judge and the hosted Decision Model, which the API starts and stops itself."""
    if name == config.JUDGE_ENDPOINT_NAME:
        raise HTTPException(409, f"{name} is the Judge's name; switch judging in its settings")
    if name == config.DECISION_MODEL_ENDPOINT_NAME:
        detail = f"{name} is the hosted Decision Model's name; choose it in the Router's settings"
        raise HTTPException(409, detail)


@router.post(api_paths.ENDPOINTS, status_code=201)
def start(start: EndpointStart, request: Request) -> dict:
    refuse_platform_endpoints(start.name)
    profile_fields = set(EndpointProfile.model_fields)
    spec = EndpointSpec.model_validate(start.model_dump(exclude={"name", *profile_fields}))
    profile = EndpointProfile.model_validate(start.model_dump(include=profile_fields))
    try:
        return start_endpoint(request.app.state, start.name, spec, profile=profile)
    except EndpointConflict as error:
        raise HTTPException(409, str(error)) from None
    except ValueError as error:
        raise HTTPException(422, f"Can't serve {start.model}: {error}") from None
    except RuntimeError as error:
        raise HTTPException(502, str(error)) from None


# What a start would pin, shown before starting.
@router.post(api_paths.PREVIEW_ENDPOINT)
def preview(spec: EndpointSpec, request: Request) -> dict:
    try:
        return preview_endpoint(request.app.state, spec).model_dump(mode="json")
    except ValueError as error:
        raise HTTPException(422, f"Can't serve {spec.model}: {error}") from None


@router.post(api_paths.STOP_ENDPOINT)
def stop(name: str, request: Request) -> dict:
    refuse_platform_endpoints(name)
    try:
        stop_endpoint(request.app.state.engine, request.app.state.model_servers, name)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    return {"name": name, "status": "stopped"}


@router.post(api_paths.RESTART_ENDPOINT)
def restart(name: str, request: Request, options: EndpointRestart | None = None) -> dict:
    refuse_platform_endpoints(name)
    try:
        share = options.gpu_memory_utilization if options else None
        return restart_endpoint(request.app.state, name, share)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    except EndpointConflict as error:
        raise HTTPException(409, str(error)) from None
    except ValueError as error:
        raise HTTPException(422, f"Can't serve Endpoint {name} again: {error}") from None
    except RuntimeError as error:
        raise HTTPException(502, str(error)) from None


@router.delete(api_paths.ENDPOINT, status_code=204)
def delete(name: str, request: Request) -> Response:
    refuse_platform_endpoints(name)
    try:
        delete_endpoint(request.app.state, name)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    except ValueError as error:
        raise HTTPException(409, str(error)) from None
    return Response(status_code=204)


@router.post(api_paths.REFRESH_ENDPOINT_KEY)
def refresh_key(name: str, request: Request) -> dict:
    engine = request.app.state.engine
    try:
        refresh_endpoint_key(engine, name)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    domain = request.app.state.model_servers.environment.domain
    return endpoint_summary(find_endpoint(engine, name), domain)


# Traefik's forwardAuth on every Endpoint route, which it sends the request's path and headers.
@router.get(api_paths.VERIFY_ENDPOINT_KEY)
def verify_endpoint_key(request: Request, response: Response) -> dict:
    """Where the Endpoint Proxy sends and traces the request, as headers; 401 without its key, 503
    while the Endpoint is paused."""
    # 1. The Endpoint's UUID, the path segment after the route prefix.
    path = urlsplit(request.headers.get("x-forwarded-uri", "")).path
    prefix = config.ENDPOINT_PATH_PREFIX.split("{")[0]
    endpoint_uuid = ""
    if path.startswith(prefix):
        endpoint_uuid = path.removeprefix(prefix).split("/")[0]

    # 2. Whether the bearer token opens that Endpoint.
    state = request.app.state
    name = opened_endpoint(request, endpoint_uuid)
    found = find_endpoint(state.engine, name)
    # Feedback on earlier answers goes to the API.
    is_feedback = path == api_paths.ENDPOINT_FEEDBACK.format(uuid=endpoint_uuid)
    if found.status == "paused" and not is_feedback:
        raise paused_for_training()

    # 3. Its vLLM, experiment and Harnesses, which Traefik puts over whatever the client sent.
    experiment_id = traces_experiment_id(state, name) or config.PROXY_UNTRACED
    namespace = state.model_servers.environment.namespace
    response.headers[config.PROXY_UPSTREAM_HEADER] = endpoint_service_url(name, namespace)
    response.headers[config.PROXY_EXPERIMENT_HEADER] = experiment_id
    response.headers[config.PROXY_HARNESSES_HEADER] = proxy_harnesses_header(state.engine, found)
    return {}


def paused_for_training() -> HTTPException:
    headers = {"Retry-After": str(config.ENDPOINT_PAUSED_RETRY_AFTER)}
    return HTTPException(503, config.ENDPOINT_PAUSED_MESSAGE, headers)


# Applies from the Endpoint's next request, running or not.
@router.put(api_paths.ENDPOINT_HARNESSES)
def harnesses(name: str, options: HarnessOptions, request: Request) -> dict:
    refuse_platform_endpoints(name)
    try:
        return set_endpoint_harnesses(request.app.state, name, options)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


# Applies from the next request, running or not.
@router.put(api_paths.ENDPOINT_PROFILE)
def profile(name: str, profile: EndpointProfile, request: Request) -> dict:
    refuse_platform_endpoints(name)
    engine = request.app.state.engine
    try:
        set_endpoint_profile(engine, name, profile)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    domain = request.app.state.model_servers.environment.domain
    return endpoint_summary(find_endpoint(engine, name), domain)


@router.put(api_paths.ENDPOINT_JUDGING)
def judging(name: str, judging: Judging, request: Request) -> dict:
    refuse_platform_endpoints(name)
    engine = request.app.state.engine
    try:
        set_endpoint_judging(engine, name, judging, datetime.now(UTC))
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    domain = request.app.state.model_servers.environment.domain
    return endpoint_summary(find_endpoint(engine, name), domain)


class Feedback(BaseModel):
    trace_id: str
    rating: Literal[config.FEEDBACK_RATINGS]


# Under the Endpoint's URL, so its users rate answers with what they call it with.
@router.post(api_paths.ENDPOINT_FEEDBACK)
def feedback(uuid: str, feedback: Feedback, request: Request) -> dict:
    state = request.app.state
    name = opened_endpoint(request, uuid)
    try:
        record_feedback(state, name, feedback.trace_id, feedback.rating, datetime.now(UTC))
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    return feedback.model_dump()


def opened_endpoint(request: Request, endpoint_uuid: str) -> str:
    """The name of the Endpoint whose key is the request's bearer token; else 401."""
    authorization = request.headers.get("authorization", "")
    key = authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else ""
    name = endpoint_opened_by(request.app.state.engine, endpoint_uuid, key)
    if name is None:
        raise HTTPException(401, "This Endpoint needs its Endpoint Key as the bearer token")
    return name
