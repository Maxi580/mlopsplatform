import json
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import httpx2 as httpx

from mlp_core import config
from mlp_core.endpoint_spec import ServingOptions, VllmModel, vllm_args
from mlp_core.model_files import can_stream
from mlp_stages.gpu_share import step_gpu_share
from mlp_stages.model_versions import model_files, model_location, model_version_tags
from mlp_stages.object_store import list_files, read_file


@contextmanager
def served_model(
    model: str, options: ServingOptions | None, served_name: str, scratch: Path
) -> Iterator[VllmModel]:
    """What a vLLM of its own loads, which serves it at LOCAL_VLLM_URL until the block ends."""
    loaded = vllm_model(model, scratch)
    args = vllm_args(options or ServingOptions(), loaded, served_name, step_gpu_share())
    with running_vllm(args):
        yield loaded


@contextmanager
def running_vllm(args: list[str]) -> Iterator[None]:
    """`vllm serve` with the args, at LOCAL_VLLM_URL until the block ends and frees its GPU."""
    vllm = subprocess.Popen(["vllm", "serve", *args])
    try:
        wait_until_ready(vllm)
        yield
    finally:
        vllm.terminate()
        vllm.wait()


def vllm_model(reference: str, scratch: Path) -> VllmModel:
    """What vLLM loads for the `hf:` or `model:` Reference, downloading what it can't stream."""
    # 1. An Adapter's files, on the model under it.
    tags = model_version_tags(reference) if reference.startswith("model:") else {}
    if tags.get("weights") == "adapter":
        adapter = model_files(reference, scratch / "adapter")
        rank = json.loads((adapter / "adapter_config.json").read_text())["r"]
        base = vllm_model(tags["base_model"], scratch)
        return replace(base, adapter_path=str(adapter), adapter_rank=rank)

    # 2. Full weights, from the object store.
    location = model_location(reference)
    paths = [item["Key"] for item in list_files(location)]
    # Repos in Mistral's own format have none.
    has_config = any(path.endswith("/config.json") for path in paths)
    model_config = json.loads(read_file(f"{location}config.json")) if has_config else {}
    if can_stream(paths, model_config):
        return VllmModel(location)
    return VllmModel(str(model_files(reference, scratch / "weights")))


# vLLM exits when the model doesn't fit or load; its own log says why.
def wait_until_ready(vllm: subprocess.Popen) -> None:
    while vllm.poll() is None:
        try:
            if httpx.get(f"{config.LOCAL_VLLM_URL}/health").is_success:
                return
        except httpx.HTTPError:
            pass
        time.sleep(config.VLLM_READY_POLL_INTERVAL.total_seconds())
    raise SystemExit(f"vLLM exited with code {vllm.returncode} before serving the model")
