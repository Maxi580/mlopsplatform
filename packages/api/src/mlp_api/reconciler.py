import logging
import threading
from datetime import UTC, datetime

from mlp_api.finetuning.pipelines.reconciler import reconcile_pipelines
from mlp_api.gpu_turns import move_gpu_queue
from mlp_api.serving.reconciler import reconcile_serving
from mlp_core import config

logger = logging.getLogger(__name__)


def reconcile_forever(state, stop: threading.Event) -> None:
    """Reconciles every RECONCILE_INTERVAL until `stop` is set; a failed round is retried."""
    while not stop.wait(config.RECONCILE_INTERVAL.total_seconds()):
        try:
            reconcile_once(state)
        except Exception:
            logger.exception("Reconciling failed")


def reconcile_once(state) -> None:
    """One round: Pipelines, the GPU Queue, Endpoints and the Runner follow their state."""
    reconcile_pipelines(state)
    try:
        move_gpu_queue(state, datetime.now(UTC))
    except Exception:
        logger.exception("Moving the GPU Queue failed")
    reconcile_serving(state)
