from fastapi import APIRouter, Request

from mlp_api.gpu.queue import gpu_overview
from mlp_core import api_paths

router = APIRouter(tags=["gpu"])


@router.get(api_paths.GPU)
def gpu(request: Request) -> dict:
    state = request.app.state
    # Up to where an Endpoint's GPU Share is safe, for the line under its field.
    return {
        **gpu_overview(state.engine),
        "recommended_max": state.settings.gpu_max_utilization,
    }
