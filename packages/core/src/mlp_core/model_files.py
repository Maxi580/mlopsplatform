from collections.abc import Iterable
from fnmatch import fnmatch

from mlp_core import config


def fetched_files(hub_files: Iterable) -> list:
    """The files of a Base Model's repo that fetch downloads: all but a second copy of weights."""
    first = [file for file in hub_files if not is_second_copy(file.rfilename)]
    # Some repos hold `consolidated` weights only.
    has_weights = any(file.rfilename.endswith((".safetensors", ".bin")) for file in first)
    return first if has_weights else list(hub_files)


def can_stream(paths: Iterable[str], model_config: dict) -> bool:
    """Whether vLLM can stream a model of these files; if not, it loads a copy on the disk."""
    quantization = model_config.get("quantization_config") or {}
    weights = [path.split("/")[-1] for path in paths if path.endswith(".safetensors")]
    # vLLM streams every *.safetensors file, so a second copy of the weights would load twice.
    return (
        quantization.get("quant_method") != "bitsandbytes"
        and bool(weights)
        and not any(is_second_copy(name) for name in weights)
    )


def is_second_copy(path: str) -> bool:
    return any(fnmatch(path, pattern) for pattern in config.SECOND_WEIGHTS)


# MLflow proxies artifacts: `mlflow-artifacts:/<path>` lives at `<path>` in its bucket.
def artifact_prefix(uri: str) -> str:
    return uri.removeprefix("mlflow-artifacts:/").rstrip("/") + "/"
