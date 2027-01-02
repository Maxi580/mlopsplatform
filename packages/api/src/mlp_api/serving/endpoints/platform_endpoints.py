from mlp_api.serving.endpoints.lifecycle import (
    delete_endpoint,
    find_endpoint,
    start_endpoint,
    stop_endpoint,
)
from mlp_core.endpoint_spec import EndpointSpec


def keep_platform_endpoint_running(state, name: str, spec: EndpointSpec | None) -> None:
    """Keeps the API's own Endpoint serving the spec, or none while the spec is None."""
    # One gone after a crash or an upgrade is started again; one no longer wanted is removed.
    found = find_endpoint(state.engine, name)
    if found is not None and (found.status == "stopped" or spec is None):
        remove_platform_endpoint(state, name)
        found = None
    if spec is not None and found is None:
        start_endpoint(state, name, spec)


def remove_platform_endpoint(state, name: str) -> None:
    """Stops the API's own Endpoint, if it runs, and deletes it."""
    found = find_endpoint(state.engine, name)
    if found is None:
        return
    if found.status != "stopped":
        stop_endpoint(state.engine, state.model_servers, name)
    delete_endpoint(state, name)
