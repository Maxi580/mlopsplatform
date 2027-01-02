from fastapi import APIRouter, HTTPException, Request, Response

from mlp_api.finetuning.model_cache.entries import free_cache_entry, list_cache_entries
from mlp_core import api_paths

router = APIRouter()


@router.get(api_paths.MODEL_CACHE)
def model_cache(request: Request) -> list[dict]:
    return [
        {
            "kind": entry.kind,
            "reference": entry.reference,
            "size_bytes": entry.size_bytes,
            "fetched_at": entry.fetched_at.isoformat(),
        }
        for entry in list_cache_entries(request.app.state.object_store)
    ]


# A Reference holds slashes, so it travels as a query parameter rather than in the path.
@router.delete(api_paths.MODEL_CACHE, status_code=204)
def free(reference: str, request: Request) -> Response:
    state = request.app.state
    try:
        free_cache_entry(state.engine, state.object_store, reference)
    except LookupError as error:
        raise HTTPException(404, str(error)) from None
    except ValueError as error:
        raise HTTPException(409, str(error)) from None
    return Response(status_code=204)
