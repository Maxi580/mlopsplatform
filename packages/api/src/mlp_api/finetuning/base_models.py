from fastapi import APIRouter, Header, Request

from mlp_api.storage.hugging_face import HuggingFace
from mlp_core import api_paths, config

router = APIRouter()


# The Web UI's Base Model picker; the browser never asks huggingface.co itself.
@router.get(api_paths.BASE_MODELS)
def base_models(
    request: Request, search: str = "", x_hf_token: str | None = Header(None)
) -> list[dict]:
    return search_base_models(request.app.state.hugging_face, search, x_hf_token)


def search_base_models(hugging_face: HuggingFace, search: str, token: str | None) -> list[dict]:
    """The curated Base Models while `search` is empty, else the Hub's text-generation models
    whose name holds every word of it, most downloaded first; each with its Reference."""
    words = search.lower().split()
    if words:
        # The Hub matches one word, so the longest asks for the fewest others to drop.
        found = hugging_face.search_models(max(words, key=len), token)
        models = [m for m in found if all(word in m["name"].lower() for word in words)]
    else:
        models = config.CURATED_BASE_MODELS
    return [
        {**model, "reference": f"hf:{model['name']}"}
        for model in models[: config.BASE_MODEL_SEARCH_RESULTS]
    ]
