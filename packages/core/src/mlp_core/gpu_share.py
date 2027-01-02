from dataclasses import dataclass

from mlp_core import config
from mlp_core.endpoint_spec import EndpointOptions, ServingOptions
from mlp_core.pipeline_request.schema import PhaseConfiguration
from mlp_core.settings import Settings


@dataclass(frozen=True)
class Gpu:
    memory_bytes: int
    shared_with_system: bool


@dataclass(frozen=True)
class ModelMemory:
    """What a model's files say, each None if they don't."""

    weights_bytes: int | None
    # The longest prompt plus reply the model allows.
    max_length: int | None


def with_gpu_share(
    options: EndpointOptions,
    model: ModelMemory,
    gpu: Gpu | None,
    settings: Settings,
) -> EndpointOptions:
    """The options with a GPU Share and length: the user's, else calculated, else the fixed ones."""
    share = options.gpu_memory_utilization
    if share is None:
        share = vllm_gpu_share(model.weights_bytes, gpu, settings)
    with_share = options.model_copy(update={"gpu_memory_utilization": share})
    return with_served_length(with_share, model, settings)


def with_served_length(
    options: ServingOptions, model: ModelMemory, settings: Settings
) -> ServingOptions:
    """The options with a length: the user's, else the model's limit."""
    # A very long limit would often fail at startup, so it is cut; unknown, vLLM decides.
    length = options.max_model_len
    if length is None and model.max_length is not None:
        length = min(model.max_length, settings.gpu_share_max_model_len)
    return options.model_copy(update={"max_model_len": length})


def vllm_gpu_share(weights_bytes: int | None, gpu: Gpu | None, settings: Settings) -> float:
    """The GPU Share to serve the weights; the fixed one if a size is unknown."""
    if weights_bytes is None or gpu is None:
        return config.SERVING_GPU_MEMORY_UTILIZATION
    reserve = settings.gpu_share_vllm_reserve_gib
    if gpu.shared_with_system:
        reserve += settings.gpu_share_shared_memory_reserve_gib
    weights = settings.gpu_share_weights_factor * weights_bytes
    need = weights + reserve * config.QUANTITY_SUFFIXES["Gi"]
    return min(settings.share_in_slices(need / gpu.memory_bytes), settings.gpu_max_utilization)


def training_memory_bytes(
    weights_bytes: int, method: str | None, teacher_bytes: int, settings: Settings
) -> float:
    """About the GPU memory it takes to train the weights, with a Teacher's beside them."""
    factor = settings.gpu_share_training_factor
    if method == "full":
        factor = settings.gpu_share_full_training_factor
    reserve = settings.gpu_share_training_reserve_gib * config.QUANTITY_SUFFIXES["Gi"]
    return factor * weights_bytes + teacher_bytes + reserve


def model_length_limit(model_config: dict) -> int | None:
    """The longest prompt plus reply the config.json allows, if it says."""
    # Multimodal models nest their language model's config.
    text = model_config.get("text_config") or model_config
    limits = [text[key] for key in config.VLLM_MAX_LENGTH_KEYS if text.get(key)]
    return min(limits, default=None)


def colocated_vllm_share(phase: PhaseConfiguration) -> float:
    """The share of GPU memory the vLLM generating the Phase's rollouts takes, if one does."""
    settings = {
        **config.ALGORITHMS[phase.algorithm]["platform_settings"],
        **phase.settings.model_dump(),
    }
    return settings.get("vllm_gpu_memory_utilization", 0) if settings.get("use_vllm") else 0
