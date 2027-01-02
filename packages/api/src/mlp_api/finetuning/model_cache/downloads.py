from mlp_api.finetuning.model_cache.entries import find_cache_entry
from mlp_api.storage.model_versions import find_referenced_model_version
from mlp_core import config
from mlp_core.pipeline_request.references import split_base_model_reference
from mlp_core.pipeline_request.schema import PipelineRequest


def fetched_references(state, request: PipelineRequest) -> list[str]:
    """Every Base Model and benchmark the Pipeline's fetch step pulls into the Model Cache."""
    distill, finetune, quantize = request.distill, request.finetune, request.quantize
    speculate, evaluate = request.speculate, request.evaluate
    base_models = []
    if distill and not distill.api_url:
        base_models.append(base_model_of(state, distill.teacher))
    if request.sweep:
        base_models.append(base_model_of(state, request.sweep.model))
        if request.sweep.teacher:
            base_models.append(base_model_of(state, request.sweep.teacher))
    if finetune:
        base_models.append(finetune.base_model)
        base_models += [
            base_model_of(state, phase.teacher) for phase in finetune.phases if phase.teacher
        ]
    if quantize:
        base_models.append(base_model_of(state, quantize.model))
    if speculate:
        base_models.append(base_model_of(state, speculate.model))
    if evaluate:
        base_models.append(base_model_of(state, evaluate.model))
    benchmarks = evaluate.benchmarks if evaluate else []
    return list(dict.fromkeys(reference for reference in base_models + benchmarks if reference))


def base_model_of(state, model: str) -> str | None:
    """The Base Model the model is or is an Adapter on; None for full weights the platform has."""
    if model.startswith("model:"):
        tags = find_referenced_model_version(state.model_registry, model).tags
        return (
            base_model_of(state, tags["base_model"]) if tags.get("weights") == "adapter" else None
        )
    return model if model.startswith("hf:") else None


def preview_downloads(state, references: list[str], token: str | None) -> dict:
    """What fetch pulls into the Model Cache, with the bytes to download and already cached."""
    downloads = [download(state, reference, token) for reference in references]
    return {
        "downloads": downloads,
        "download_bytes": sum(d["bytes"] or 0 for d in downloads if not d["cached"]),
        "cached_bytes": sum(d["bytes"] or 0 for d in downloads if d["cached"]),
    }


# Bytes are None when Hugging Face can't say; a benchmark's come from the catalog.
def download(state, reference: str, token: str | None) -> dict:
    is_base_model = reference.startswith("hf:")
    found = find_cache_entry(state.object_store, reference)
    cached = found is not None and found.complete
    if cached:
        size = found.size_bytes
    elif is_base_model:
        size = state.hugging_face.model_size(*split_base_model_reference(reference), token)
    else:
        size = config.BENCHMARKS[reference]["size_bytes"]
    kind = "base_model" if is_base_model else "benchmark"
    return {"kind": kind, "ref": reference, "bytes": size, "cached": cached}
