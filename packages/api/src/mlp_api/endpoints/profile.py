import json
import logging
import math
import struct
from typing import Annotated

from pydantic import Field
from sqlalchemy import Engine, update

from mlp_api.endpoints.table import endpoint
from mlp_api.models.mlflow import MLflow
from mlp_api.models.registry import find_referenced_model_version
from mlp_api.pipelines.hugging_face import HuggingFace
from mlp_api.storage.object_store import ObjectStore
from mlp_core.pipeline_request.references import split_base_model_reference
from mlp_core.pipeline_request.schema import Strict

logger = logging.getLogger(__name__)
Text = Annotated[str, Field(min_length=1)]


class Note(Strict):
    label: Text
    text: str


class EndpointProfile(Strict):
    """What an Endpoint is good at, in its users' words; the Router's Decision Model reads it."""

    tags: list[Text] = []
    notes: list[Note] = []


def set_endpoint_profile(engine: Engine, name: str, profile: EndpointProfile) -> None:
    """Stores the Profile, live from the next request; LookupError if there is no such Endpoint."""
    with engine.begin() as connection:
        changed = connection.execute(
            update(endpoint).where(endpoint.c.name == name).values(**profile.model_dump())
        ).rowcount
    if not changed:
        raise LookupError(f"No Endpoint {name}")


def find_parameter_count(
    reference: str, hugging_face: HuggingFace, model_registry: MLflow, object_store: ObjectStore
) -> int | None:
    """The pinned model's parameters from its safetensors metadata; None if they don't say."""
    # Never fails a start: the size only helps the Router choose.
    try:
        return parameter_count(reference, hugging_face, model_registry, object_store)
    except Exception:
        logger.warning("The parameters of %s can't be counted", reference, exc_info=True)
        return None


def parameter_count(
    reference: str, hugging_face: HuggingFace, model_registry: MLflow, object_store: ObjectStore
) -> int | None:
    """The pinned model's parameters; None if its files don't say."""
    # 1. A Base Model, as Hugging Face counts it.
    if reference.startswith("hf:"):
        return hugging_face.parameter_count(*split_base_model_reference(reference))

    # 2. An Adapter counts as its base, and quantizing doesn't make a model smaller.
    found = find_referenced_model_version(model_registry, reference)
    if found.tags.get("weights") == "adapter":
        source = found.tags["base_model"]
    else:
        source = found.tags.get("parent") if "quantization" in found.tags else None
    if source:
        return parameter_count(source, hugging_face, model_registry, object_store)

    # 3. Else the shapes in each weights file's header: its length in 8 bytes, then JSON.
    bucket, count = model_registry.artifact_bucket, 0
    for item in object_store.list_objects(bucket, found.artifact_prefix):
        if not item["Key"].endswith(".safetensors"):
            continue
        (length,) = struct.unpack("<Q", object_store.read_range(bucket, item["Key"], 0, 8))
        header = json.loads(object_store.read_range(bucket, item["Key"], 8, length))
        header.pop("__metadata__", None)
        count += sum(math.prod(tensor["shape"]) for tensor in header.values())
    return count or None
