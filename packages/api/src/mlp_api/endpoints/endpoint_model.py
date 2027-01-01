import json
from dataclasses import dataclass, field, replace

from mlp_api.models.mlflow import MLflow
from mlp_api.models.registry import find_referenced_model_version
from mlp_api.pipelines.hugging_face import HuggingFace, find_base_model
from mlp_api.storage.object_store import ObjectStore
from mlp_core import config
from mlp_core.endpoint_spec import Speculative, VllmModel
from mlp_core.model_files import can_stream
from mlp_core.pipeline_request.references import cache_prefix, model_reference


@dataclass(frozen=True)
class EndpointModel:
    """What vLLM loads, and what the Endpoint's pod fetches or downloads for it first."""

    vllm: VllmModel
    # Every Reference the Endpoint uses, pinned, its model first.
    references: list[str]
    # The Base Models fetch puts into the Model Cache first.
    base_models: list[str] = field(default_factory=list)
    # `s3://<bucket>/<prefix>` of files vLLM can't stream -> the directory they are copied to.
    downloads: dict[str, str] = field(default_factory=dict)


def find_endpoint_model(
    reference: str, hugging_face: HuggingFace, model_registry: MLflow, object_store: ObjectStore
) -> EndpointModel:
    """What vLLM loads for the `hf:` or `model:` Reference; ValueError saying why it can't."""
    # 1. A Base Model, from the Model Cache; Endpoints have no Hugging Face token.
    if reference.startswith("hf:"):
        pinned, model = find_base_model(hugging_face, reference, None)
        vllm = VllmModel(
            cached_files(object_store, pinned),
            tool_parser=config.TOOL_PARSERS.get(model.model_type),
            reasoning_parser=config.REASONING_PARSERS.get(model.model_type),
        )
        served = EndpointModel(vllm, [pinned], [pinned])
        return served if model.streamable else with_weights_on_disk(served)

    # 2. Full weights, from the Model Version's files.
    found = find_referenced_model_version(model_registry, reference)
    pinned = model_reference(found.name, found.version)
    if "speculator" in found.tags:
        verifier = found.tags["verifier"]
        raise ValueError(f"{pinned} is a Speculator; serve {verifier} with it in `speculative`")
    bucket = model_registry.artifact_bucket
    files = f"s3://{bucket}/{found.artifact_prefix}"
    if found.tags.get("weights") != "adapter":
        vllm = VllmModel(
            files,
            tool_parser=tool_parser_tag(found.tags),
            # Model Versions registered before the tag serve without one.
            reasoning_parser=config.REASONING_PARSERS.get(found.tags.get("model_type")),
        )
        served = EndpointModel(vllm, [pinned])
        paths = [item["Key"] for item in object_store.list_objects(bucket, found.artifact_prefix)]
        model_config = json.loads(object_store.read(bucket, f"{found.artifact_prefix}config.json"))
        return served if can_stream(paths, model_config) else with_weights_on_disk(served)

    # 3. An Adapter on its base; an uploaded one has no parser of its own and takes its base's.
    base = find_endpoint_model(found.tags["base_model"], hugging_face, model_registry, object_store)
    adapter_config = object_store.read(bucket, f"{found.artifact_prefix}adapter_config.json")
    vllm = replace(
        base.vllm,
        adapter_path=config.ENDPOINT_ADAPTER_DIRECTORY,
        adapter_rank=json.loads(adapter_config)["r"],
        tool_parser=tool_parser_tag(found.tags, base.vllm.tool_parser),
    )
    downloads = {**base.downloads, files: config.ENDPOINT_ADAPTER_DIRECTORY}
    return EndpointModel(vllm, [pinned, *base.references], base.base_models, downloads)


def cached_files(object_store: ObjectStore, base_model: str) -> str:
    return f"s3://{object_store.bucket}/{cache_prefix(base_model)}"


def with_weights_on_disk(model: EndpointModel) -> EndpointModel:
    """The model loaded from a copy on the pod's disk instead of streamed."""
    if model.vllm.path == config.ENDPOINT_WEIGHTS_DIRECTORY:
        return model
    vllm = replace(model.vllm, path=config.ENDPOINT_WEIGHTS_DIRECTORY)
    downloads = {model.vllm.path: config.ENDPOINT_WEIGHTS_DIRECTORY, **model.downloads}
    return replace(model, vllm=vllm, downloads=downloads)


def add_drafter(
    model: EndpointModel,
    speculative: Speculative,
    hugging_face: HuggingFace,
    model_registry: MLflow,
    object_store: ObjectStore,
) -> tuple[EndpointModel, str | None]:
    """The model with the drafter vLLM loads beside it, and the drafter pinned; else ValueError."""
    # 1. `ngram` drafts from the context.
    if speculative.model is None:
        return model, None

    # 2. vLLM loads both models one way, and may not stream a drafter.
    model = with_weights_on_disk(model)

    # 3. A Base Model, from the Model Cache; a Speculator on the hub is the hub's to answer for.
    if speculative.model.startswith("hf:"):
        pinned, _ = find_base_model(hugging_face, speculative.model, None)
        files = cached_files(object_store, pinned)
        with_drafter = replace(
            model,
            vllm=replace(model.vllm, drafter_path=config.ENDPOINT_DRAFTER_DIRECTORY),
            references=[*model.references, pinned],
            base_models=[*model.base_models, pinned],
            downloads={**model.downloads, files: config.ENDPOINT_DRAFTER_DIRECTORY},
        )
        return with_drafter, pinned

    # 4. A Model Version: a Speculator trained for exactly this model, or full weights for `draft`.
    found = find_referenced_model_version(model_registry, speculative.model)
    pinned, served = model_reference(found.name, found.version), model.references[0]
    speculator = found.tags.get("speculator")
    if speculator:
        if found.tags["verifier"] != served:
            raise ValueError(f"{pinned} was trained for {found.tags['verifier']}, not {served}")
        if speculative.method != speculator:
            msg = f"{pinned} is a {speculator} Speculator; serve it with method `{speculator}`"
            raise ValueError(msg)
    elif speculative.method != "draft":
        raise ValueError(f"{pinned} is no Speculator; draft with it as method `draft`")
    elif found.tags.get("weights") == "adapter":
        raise ValueError(f"{pinned} is an Adapter; `draft` drafts with full weights")
    files = f"s3://{model_registry.artifact_bucket}/{found.artifact_prefix}"
    vllm = replace(model.vllm, drafter_path=config.ENDPOINT_DRAFTER_DIRECTORY)
    downloads = {**model.downloads, files: config.ENDPOINT_DRAFTER_DIRECTORY}
    references = [*model.references, pinned]
    return replace(model, vllm=vllm, references=references, downloads=downloads), pinned


# Model Versions tag `none` for a model served without tool calling.
def tool_parser_tag(tags: dict[str, str], default: str | None = None) -> str | None:
    tool_parser = tags.get("tool_parser", default)
    return None if tool_parser == "none" else tool_parser
