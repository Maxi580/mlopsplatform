import os
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

from mlp_core import config
from mlp_core.model_files import artifact_prefix
from mlp_core.pipeline_request.references import (
    cache_prefix,
    model_reference,
    split_model_reference,
)
from mlp_core.pipeline_request.schema import PipelineRequest
from mlp_stages.object_store import download_files, platform_location


def model_with_adapter(reference: str, scratch: Path) -> tuple[str, Path, Path | None]:
    """The model's base, the base's files, and the files of the model's Adapter, if it is one."""
    files = model_files(reference, scratch / "model")
    if reference.startswith("hf:"):
        return reference, files, None
    tags = model_version_tags(reference)
    if tags["weights"] != "adapter":
        return reference, files, None
    base = tags["base_model"]
    return base, model_files(base, scratch / "base"), files


def model_files(reference: str, destination: Path) -> Path:
    """The destination, holding the `hf:` or `model:` Reference's files once downloaded."""
    return download_files(model_location(reference), destination)


def model_location(reference: str) -> str:
    """Where the model's files lie in the object store: the Model Cache or MLflow's bucket."""
    if reference.startswith("hf:"):
        return platform_location(cache_prefix(reference))
    name, version = split_model_reference(reference)
    source = mlflow.MlflowClient().get_model_version(name, str(version)).source
    return f"s3://{os.environ['MLFLOW_BUCKET']}/{artifact_prefix(source)}"


def model_version_tags(reference: str) -> dict[str, str]:
    name, version = split_model_reference(reference)
    return mlflow.MlflowClient().get_model_version(name, str(version)).tags


# A Model Version keeps its parser, which an upload may name for an unknown model_type; an Adapter
# without one takes its base's.
def tool_parser_of(reference: str, model_type: str) -> str:
    """The tool parser of a model built from the Reference."""
    if reference.startswith("model:"):
        tags = model_version_tags(reference)
        if "tool_parser" in tags:
            return tags["tool_parser"]
        if tags["weights"] == "adapter":
            return tool_parser_of(tags["base_model"], model_type)
    return config.TOOL_PARSERS.get(model_type, "none")


def register_model_version(
    model_directory: Path,
    run_id: str,
    request: PipelineRequest,
    tags: dict[str, str],
    name: str | None = None,
) -> str:
    """The files' `model:` Reference, logged as the next version of `name` or the Pipeline's."""
    name = name or request.name
    # 1. The resolved request travels with the weights.
    (model_directory / config.PIPELINE_REQUEST_FILE).write_text(request.model_dump_json(indent=1))

    # 2. Into the step's Run, where the step logged its params and metrics.
    client = mlflow.MlflowClient()
    client.log_artifacts(run_id, str(model_directory), "model")

    # 3. The next Model Version, with its lineage; another Pipeline may create the name first.
    try:
        client.create_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_ALREADY_EXISTS":
            raise
    registered = client.create_model_version(
        name,
        source=f"{client.get_run(run_id).info.artifact_uri}/model",
        run_id=run_id,
        tags=tags,
    )
    return model_reference(name, int(registered.version))


# A template that drops the tools a client sends can't teach or serve tool calls (#16).
def renders_tools(tokenizer) -> bool:
    if tokenizer.chat_template is None:
        return False
    tool = {
        "type": "function",
        "function": {
            "name": "probe_tool",
            "description": "Shows whether the template renders tools.",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    conversation = [{"role": "user", "content": "Hi"}]
    try:
        text = tokenizer.apply_chat_template(conversation, tools=[tool], tokenize=False)
    except Exception:
        return False
    return "probe_tool" in text
