import threading

from mlp_api.serving.endpoints.lifecycle import find_endpoint
from mlp_api.serving.endpoints.platform_endpoints import (
    keep_platform_endpoint_running,
    remove_platform_endpoint,
)
from mlp_api.serving.router.settings import (
    RouterSettings,
    router_key,
    router_settings,
    store_router_settings,
)
from mlp_core import config

# Saving the settings and the reconciler never start the hosted Decision Model twice.
router_lock = threading.Lock()


def save_router_settings(state, settings: RouterSettings) -> None:
    """Stores the settings and starts, replaces or removes the hosted Decision Model to match;
    ValueError if the Decision Model can't be, after which the Router stays off."""
    with router_lock:
        # 1. Switched on, a Decision Model on an Endpoint names a running one users started;
        # nothing changes else.
        name = settings.decision_model.endpoint if settings.enabled else None
        found = name and find_endpoint(state.engine, name)
        if name and (
            name in config.PLATFORM_ENDPOINT_NAMES or not found or found.status != "running"
        ):
            raise ValueError(f"No running Endpoint {name} can be the Decision Model")

        # 2. Another hosted model, or none, ends the one that runs; a new prompt alone doesn't.
        if settings.hosted_spec() != router_settings(state.engine).hosted_spec():
            remove_platform_endpoint(state, config.DECISION_MODEL_ENDPOINT_NAME)
        store_router_settings(state.engine, settings)

        # 3. Started at once, so a model that can't be served is reported now.
        try:
            keep_decision_model_running(state)
        except ValueError:
            store_router_settings(state.engine, settings.model_copy(update={"enabled": False}))
            raise


def reconcile_router(state) -> None:
    """Keeps the hosted Decision Model running while the Router is on and hosts one, else none."""
    with router_lock:
        keep_decision_model_running(state)


def keep_decision_model_running(state) -> None:
    spec = router_settings(state.engine).hosted_spec()
    keep_platform_endpoint_running(state, config.DECISION_MODEL_ENDPOINT_NAME, spec)


def router_summary(state) -> dict:
    """The settings, the fixed prompt, the URL and Router Key, and the hosted Decision Model's
    status and pinned model, both None while there is none."""
    engine = state.engine
    found = find_endpoint(engine, config.DECISION_MODEL_ENDPOINT_NAME)
    return {
        **router_settings(engine).model_dump(mode="json"),
        "fixed_prompt": config.DECISION_PROMPT_FIXED,
        "url": config.ROUTER_URL.format(domain=state.model_servers.environment.domain),
        "key": router_key(engine),
        "status": found and found.status,
        "model": found and found.spec["model"],
    }
