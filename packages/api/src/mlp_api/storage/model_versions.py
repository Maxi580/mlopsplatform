from mlp_api.storage.hugging_face import HuggingFace
from mlp_api.storage.mlflow import MLflow, ModelVersion
from mlp_api.storage.object_store import ObjectStore
from mlp_core.pipeline_request.references import split_base_model_reference, split_model_reference


def find_referenced_model_version(model_registry: MLflow, reference: str) -> ModelVersion:
    """The version a `model:` Reference names, else the latest; ValueError if there is none."""
    name, version = split_model_reference(reference)
    found = find_model_version(model_registry, name, version)
    if found is None and version is None:
        raise ValueError(f"no Registered Model `{name}`")
    if found is None:
        raise ValueError(f"`{name}` has no version {version}")
    return found


def find_model_version(
    model_registry: MLflow, name: str, version: int | None = None
) -> ModelVersion | None:
    """The version if it exists, the latest one when none is named, else None."""
    found = [
        v
        for v in model_registry.model_versions()
        if v.name == name and version in (None, v.version)
    ]
    return max(found, key=lambda v: v.version, default=None)


def model_file_reader(
    model: str,
    token: str | None,
    hugging_face: HuggingFace,
    model_registry: MLflow,
    object_store: ObjectStore,
):
    """Reads one file of the pinned Base Model or Model Version, or None if it has none."""
    if model.startswith("hf:"):
        repo, commit = split_base_model_reference(model)
        return lambda path: hugging_face.model_file(repo, commit, path, token)
    found = find_referenced_model_version(model_registry, model)
    bucket = model_registry.artifact_bucket
    keys = {item["Key"] for item in object_store.list_objects(bucket, found.artifact_prefix)}
    return lambda path: (
        object_store.read(bucket, found.artifact_prefix + path)
        if found.artifact_prefix + path in keys
        else None
    )


# Model Versions tag `none` for a model served without tool calling.
def tool_parser_tag(tags: dict[str, str], default: str | None = None) -> str | None:
    tool_parser = tags.get("tool_parser", default)
    return None if tool_parser == "none" else tool_parser
