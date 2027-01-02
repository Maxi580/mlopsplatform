import logging

from mlp_api.gpu.cluster import Cluster
from mlp_core.gpu_share import Gpu

logger = logging.getLogger(__name__)


def find_gpu(cluster: Cluster) -> Gpu | None:
    """The size of a GPU, as machines are identical; None if no reporter says."""
    try:
        readings = cluster.machine_gpu_readings().values()
        reading = next((gpus[0] for gpus in readings if gpus), None)
        return reading and Gpu(reading["memory_total_bytes"], reading["shared_with_system"])
    # Starting work matters more than its calculated share.
    except Exception:
        logger.warning("No GPU size to calculate GPU Shares with", exc_info=True)
        return None
