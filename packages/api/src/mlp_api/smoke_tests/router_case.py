import logging

from mlp_api.endpoints.lifecycle import find_endpoint, start_endpoint, stop_endpoint
from mlp_api.endpoints.profile import EndpointProfile
from mlp_api.endpoints.request_traces import span_attributes
from mlp_api.router.lifecycle import save_router_settings
from mlp_api.router.settings import RouterSettings, router_settings
from mlp_api.smoke_tests.traces import is_traced_in_full
from mlp_core import config
from mlp_core.endpoint_spec import EndpointSpec

logger = logging.getLogger(__name__)
# What the case switches the Router to: on, hosting the default Decision Model.
ROUTER_ON = RouterSettings(enabled=True)


def router_case_result(state, smoke_test: str, case: dict) -> str:
    """The serve-router case's result so far, as it routes a chat to its two Endpoints through the
    hosted Decision Model, then stops them and switches the Router back."""
    # 1. The Router on and the two Endpoints with their Profiles, each started once.
    names = [f"{smoke_test}-{suffix}" for suffix in config.SMOKE_TEST_ROUTER_ENDPOINTS]
    started = False
    try:
        if router_settings(state.engine) != ROUTER_ON:
            save_router_settings(state, ROUTER_ON)
            started = True
        for name, profile in zip(names, config.SMOKE_TEST_ROUTER_ENDPOINTS.values(), strict=True):
            if find_endpoint(state.engine, name) is None:
                spec, profile = EndpointSpec(model=case["model"]), EndpointProfile(**profile)
                start_endpoint(state, name, spec, smoke_test=True, profile=profile)
                started = True
    except Exception:
        logger.exception("The Smoke Test's Router or its Endpoints did not start")
        started, passed = False, False
    else:
        # 2. Once the Decision Model and both Endpoints are ready, a routed chat.
        found = [
            find_endpoint(state.engine, name)
            for name in (*names, config.DECISION_MODEL_ENDPOINT_NAME)
        ]
        if started or any(
            f is None or f.status in config.ENDPOINT_STARTING_STATUSES for f in found
        ):
            return "pending"
        passed = all(f.status == "running" for f in found) and routes_a_chat(state, names)

    # 3. Its Endpoints stopped and the Router as it was.
    for name in names:
        endpoint = find_endpoint(state.engine, name)
        if endpoint is not None and endpoint.status != "stopped":
            stop_endpoint(state.engine, state.cluster, name)
    restore_router(state, case)
    return "passed" if passed else "failed"


def routes_a_chat(state, names: list[str]) -> bool:
    """Whether a chat through the Router is answered by one of the names, its trace holding the
    decision."""
    request = config.SMOKE_TEST_CHAT_REQUEST
    try:
        trace_id, chosen = state.cluster.send_routed_chat_request(
            {**request, "allowed_endpoints": names}
        )
        if chosen not in names or not is_traced_in_full(state.model_registry, trace_id, request):
            return False
        [trace] = state.model_registry.batch_get_traces([trace_id])
    except Exception:
        logger.exception("The Smoke Test's Router did not answer a chat request")
        return False
    return span_attributes(trace, config.ROUTER_DECISION_SPAN) is not None


def restore_router(state, case: dict) -> None:
    """The Router as before the case, unless it was changed since the case switched it on."""
    if router_settings(state.engine) != ROUTER_ON:
        return
    try:
        save_router_settings(state, RouterSettings.model_validate(case["restore"]))
    except ValueError:
        # Its Decision Model's Endpoint was deleted meanwhile; off is the safe way back.
        logger.exception("The Router's settings before the Smoke Test can't be restored")
        restored = RouterSettings.model_validate({**case["restore"], "enabled": False})
        save_router_settings(state, restored)
