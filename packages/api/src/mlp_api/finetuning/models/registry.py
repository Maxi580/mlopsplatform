from sqlalchemy import Engine

from mlp_api.finetuning.in_use import refuse_while_in_use
from mlp_api.finetuning.pipelines.lifecycle import mlflow_run_urls
from mlp_api.storage.mlflow import MLflow
from mlp_api.storage.model_versions import find_model_version, find_referenced_model_version
from mlp_api.storage.object_store import ObjectStore
from mlp_core.pipeline_request.references import model_reference


def list_models(engine: Engine, model_registry: MLflow, object_store: ObjectStore) -> list[dict]:
    """Every Registered Model's versions, oldest first, with sizes, lineage and Pipeline's Run."""
    models, run_urls = {}, mlflow_run_urls(engine)
    for found in sorted(model_registry.model_versions(), key=lambda v: (v.name, v.version)):
        size = object_store.size_of(model_registry.artifact_bucket, found.artifact_prefix)
        models.setdefault(found.name, []).append(
            {
                "version": found.version,
                "size_bytes": size,
                "tags": found.tags,
                "pipeline_mlflow_run_url": run_urls.get(found.tags.get("pipeline")),
            }
        )
    return [{"name": name, "versions": versions} for name, versions in models.items()]


def pin_full_weights(model_registry: MLflow, reference: str) -> str:
    """The `model:` Reference pinned to a full-weight version; ValueError saying why it can't be."""
    found = find_referenced_model_version(model_registry, reference)
    pinned = model_reference(found.name, found.version)
    if found.tags.get("weights") == "adapter":
        raise ValueError(f"{pinned} is an Adapter; only full weights can be built on")
    return pinned


def model_version_files(
    model_registry: MLflow, object_store: ObjectStore, name: str, version: int, address: str
) -> list[dict]:
    """Each file of the version with its size and a presigned URL; LookupError if unknown."""
    found = find_model_version(model_registry, name, version)
    if found is None:
        raise LookupError(f"Registered Model {name} has no version {version}")
    bucket = model_registry.artifact_bucket
    return [
        {
            "path": item["Key"].removeprefix(found.artifact_prefix),
            "size_bytes": item["Size"],
            "url": object_store.download_url(item["Key"], address, bucket),
        }
        for item in object_store.list_objects(bucket, found.artifact_prefix)
    ]


def delete_model_version(
    engine: Engine, model_registry: MLflow, object_store: ObjectStore, name: str, version: int
) -> None:
    """Deletes the version and its files; LookupError if unknown, ValueError while in use."""
    # 1. The version, as the registry knows it.
    found = find_model_version(model_registry, name, version)
    if found is None:
        raise LookupError(f"Registered Model {name} has no version {version}")

    # 2. Refused while an unfinished Pipeline uses it or is still producing it.
    refuse_while_in_use(
        engine, model_reference(name, version), produced_by=found.tags.get("pipeline")
    )

    # 3. The registry entry, then its files.
    model_registry.delete_model_version(name, version)
    object_store.delete_all(model_registry.artifact_bucket, found.artifact_prefix)
