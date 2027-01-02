from fastapi import APIRouter, Request

from mlp_api.finetuning import base_models, checkpoints
from mlp_api.finetuning.datasets import routes as datasets
from mlp_api.finetuning.model_cache import routes as model_cache
from mlp_api.finetuning.models import routes as models
from mlp_api.finetuning.pipelines import routes as pipelines
from mlp_core import api_paths
from mlp_core.settings import size_in_bytes

router = APIRouter(tags=["finetuning"])
for part in (pipelines, datasets, models, checkpoints, base_models, model_cache):
    router.include_router(part.router)


# Object store usage per bucket, so users know when to clean up.
@router.get(api_paths.STORAGE)
def storage(request: Request) -> dict:
    sizes = request.app.state.object_store.bucket_sizes()
    return {
        "buckets": [{"name": name, "size_bytes": sizes[name]} for name in sorted(sizes)],
        "capacity_bytes": size_in_bytes(request.app.state.settings.object_store_size),
    }
