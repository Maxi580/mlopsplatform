import logging
from datetime import UTC, datetime

from kubernetes.client.exceptions import ApiException
from sqlalchemy import select, update

from mlp_api.gpu.queue import endpoints_in
from mlp_api.serving.endpoints.lifecycle import (
    can_load_model,
    endpoints_lock,
    set_status,
    start_model_server,
)
from mlp_api.serving.endpoints.stats import endpoint_stats_summary, fetch_endpoint_stats
from mlp_core import config
from mlp_core.tables import endpoint, not_stopped

logger = logging.getLogger(__name__)


def pause_endpoints(state) -> bool:
    """Marks every Endpoint that runs or starts paused, so no new request comes; whether any was."""
    active = endpoint.c.status.in_(config.ENDPOINT_ACTIVE_STATUSES)
    with endpoints_lock, state.engine.begin() as connection:
        marked = connection.execute(update(endpoint).where(active).values(status="paused"))
        return marked.rowcount > 0


def still_answering(state) -> bool:
    """Whether a paused Endpoint works on a request it took before, or is too busy to say."""
    model_servers = state.model_servers
    paused = endpoints_in(state.engine, "paused")
    ready = [name for name in paused if model_servers.endpoint_state(name) == "running"]
    for stats in fetch_endpoint_stats(model_servers, ready).values():
        load = stats and endpoint_stats_summary(stats)
        if load is None or load["running"] or load["waiting"]:
            return True
    return False


def stop_model_servers(state) -> None:
    """Deletes the vLLM of every paused Endpoint, and of failed ones, which Kubernetes retries."""
    with endpoints_lock:
        for name in endpoints_in(state.engine, "paused", "failed"):
            state.model_servers.stop_model_server(name)


def restore_next_endpoint(state, now: datetime) -> bool:
    """Starts the oldest paused Endpoint once the one before is ready or failed; whether any is
    still to come back."""
    # 1. Nothing may load beside the next one: no failed one's retries, and none the API started
    # just before it stopped.
    stop_model_servers(state)

    with endpoints_lock:
        query = select(endpoint).where(not_stopped).order_by(endpoint.c.id)
        with state.engine.connect() as connection:
            rows = connection.execute(query).all()

        # 2. The one before, unless it takes too long.
        for row in rows:
            if row.status in config.ENDPOINT_STARTING_STATUSES:
                if not takes_too_long(row, now):
                    return True
                state.model_servers.stop_model_server(row.name)
                failure = config.ENDPOINT_RESTORE_TIMEOUT_FAILURE
                set_status(state.engine, row.name, "failed", failure=failure)

        # 3. The next one, once the GPU has room; one Kubernetes refuses doesn't hold up the others.
        paused = [row for row in rows if row.status == "paused"]
        if paused and can_load_model(state):
            try:
                start_model_server(state, paused[0], now)
            except ApiException as error:
                logger.exception("Restoring Endpoint %s failed", paused[0].name)
                failure = f"Kubernetes did not start it again: {error}"
                set_status(state.engine, paused[0].name, "failed", failure=failure)
        return bool(paused)


def takes_too_long(row, now: datetime) -> bool:
    # SQLite, which tests use, keeps no time zone.
    started_at = row.started_at.replace(tzinfo=row.started_at.tzinfo or UTC)
    return now - started_at > config.ENDPOINT_RESTORE_TIMEOUT
