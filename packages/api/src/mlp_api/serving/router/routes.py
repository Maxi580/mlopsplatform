import secrets

from fastapi import APIRouter, HTTPException, Request, Response

from mlp_api.gpu.queue import endpoints_in
from mlp_api.serving.endpoints.lifecycle import EndpointConflict
from mlp_api.serving.endpoints.routes import paused_for_training
from mlp_api.serving.router.candidates import router_candidates
from mlp_api.serving.router.lifecycle import router_summary, save_router_settings
from mlp_api.serving.router.settings import (
    RouterSettings,
    refresh_router_key,
    router_key,
    router_settings,
)
from mlp_core import api_paths, config

router = APIRouter()


@router.get(api_paths.ROUTER)
def summary(request: Request) -> dict:
    return router_summary(request.app.state)


@router.put(api_paths.ROUTER)
def save(settings: RouterSettings, request: Request) -> dict:
    try:
        save_router_settings(request.app.state, settings)
    except EndpointConflict as error:
        raise HTTPException(409, str(error)) from None
    except ValueError as error:
        raise HTTPException(422, f"Can't use the Decision Model: {error}") from None
    except RuntimeError as error:
        raise HTTPException(502, str(error)) from None
    return router_summary(request.app.state)


@router.post(api_paths.REFRESH_ROUTER_KEY)
def refresh_key(request: Request) -> dict:
    refresh_router_key(request.app.state.engine)
    return router_summary(request.app.state)


# Traefik's forwardAuth on the Router's route; the body stays with Traefik.
@router.get(api_paths.VERIFY_ROUTER_KEY)
def verify_router_key(request: Request, response: Response) -> dict:
    """The Router as the upstream, which Traefik puts over what the client sent; 404 while the
    Router is off, 401 without its key, 503 while every Endpoint it chooses from is paused."""
    engine = request.app.state.engine
    if not router_settings(engine).enabled:
        raise HTTPException(404, "The Router is off; switch it on in the Serving tab")
    authorization = request.headers.get("authorization", "")
    key = authorization.removeprefix("Bearer ") if authorization.startswith("Bearer ") else ""
    if not secrets.compare_digest(key.encode(), router_key(engine).encode()):
        raise HTTPException(401, "The Router needs its Router Key as the bearer token")
    running = set(endpoints_in(engine, "running")) - set(config.PLATFORM_ENDPOINT_NAMES)
    if endpoints_in(engine, "paused") and not running:
        raise paused_for_training()
    response.headers[config.PROXY_UPSTREAM_HEADER] = config.PROXY_ROUTED
    response.headers[config.PROXY_EXPERIMENT_HEADER] = config.PROXY_UNTRACED
    return {}


@router.get(api_paths.ROUTER_CANDIDATES)
def candidates(request: Request) -> dict:
    return router_candidates(request.app.state)
