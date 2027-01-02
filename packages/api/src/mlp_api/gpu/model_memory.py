import json
from dataclasses import replace

from mlp_api.storage.hugging_face import HuggingFace
from mlp_api.storage.mlflow import MLflow
from mlp_api.storage.model_versions import find_referenced_model_version, model_file_reader
from mlp_api.storage.object_store import ObjectStore
from mlp_core import config
from mlp_core.gpu_share import ModelMemory, model_length_limit
from mlp_core.pipeline_request.references import split_base_model_reference


def find_model_memory(
    model: str,
    token: str | None,
    hugging_face: HuggingFace,
    model_registry: MLflow,
    object_store: ObjectStore,
) -> ModelMemory:
    """The pinned model's weights' size and length limit, each None if its files don't say."""
    # 1. An Adapter is its base plus its own file.
    if model.startswith("model:"):
        found = find_referenced_model_version(model_registry, model)
        if found.tags.get("weights") == "adapter":
            base = find_model_memory(
                found.tags["base_model"], token, hugging_face, model_registry, object_store
            )
            adapter = found.artifact_prefix + config.ADAPTER_WEIGHTS_FILE
            size = object_store.size_of(model_registry.artifact_bucket, adapter)
            if base.weights_bytes is None:
                return base
            return replace(base, weights_bytes=base.weights_bytes + size)

    # 2. The size of the weights, and the limit in the config.json.
    read = model_file_reader(model, token, hugging_face, model_registry, object_store)
    weights_bytes = weights_size(model, read, token, hugging_face, model_registry, object_store)
    return ModelMemory(weights_bytes, length_limit_in(read("config.json")))


def weights_size(
    model: str,
    read,
    token: str | None,
    hugging_face: HuggingFace,
    model_registry: MLflow,
    object_store: ObjectStore,
) -> int | None:
    """The bytes of the weights alone: all of a repo's files can hold them twice over."""
    # 1. The index of sharded weights.
    index = read(config.WEIGHTS_INDEX_FILE)
    if index is not None:
        try:
            return json.loads(index)["metadata"]["total_size"]
        except (ValueError, KeyError, TypeError):
            return None

    # 2. Else the one file they fit in.
    if model.startswith("hf:"):
        repo, commit = split_base_model_reference(model)
        return hugging_face.model_file_size(repo, commit, config.WEIGHTS_FILE, token)
    found = find_referenced_model_version(model_registry, model)
    file = found.artifact_prefix + config.WEIGHTS_FILE
    return object_store.size_of(model_registry.artifact_bucket, file) or None


def length_limit_in(model_config: bytes | None) -> int | None:
    if model_config is None:
        return None
    try:
        return model_length_limit(json.loads(model_config))
    except ValueError:
        return None
