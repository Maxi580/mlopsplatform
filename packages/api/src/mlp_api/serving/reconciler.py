import logging
from datetime import UTC, datetime

from mlp_api.serving.endpoints.history_retention import trim_endpoint_history
from mlp_api.serving.endpoints.lifecycle import reconcile_endpoints
from mlp_api.serving.endpoints.stats_history import sample_endpoint_stats
from mlp_api.serving.harnesses.calls import trim_harness_calls
from mlp_api.serving.harnesses.registry import load_harnesses_into_runner
from mlp_api.serving.judge.lifecycle import reconcile_judge
from mlp_api.serving.router.lifecycle import reconcile_router

logger = logging.getLogger(__name__)


def reconcile_serving(state) -> None:
    """Endpoints, the platform's own models and the Runner follow their state."""
    now = datetime.now(UTC)
    # 1. The Endpoints, from their servers.
    reconcile_endpoints(state)

    # 2. The platform's own models; if one fails, the round goes on and the next one tries again.
    try:
        reconcile_judge(state)
    except Exception:
        logger.exception("Keeping the Judge running failed")
    try:
        reconcile_router(state)
    except Exception:
        logger.exception("Keeping the hosted Decision Model running failed")

    # 3. New Server Samples, and history past its retention deleted.
    sample_endpoint_stats(state, now)
    trim_endpoint_history(state, now)
    trim_harness_calls(state.engine, now)

    # 4. The Harnesses the Runner lacks or has in an older version.
    try:
        load_harnesses_into_runner(state)
    except Exception:
        logger.exception("Loading Harnesses into the Runner failed")
