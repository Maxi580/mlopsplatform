from functools import cache

from mlp_api.gpu.machines import find_gpu
from mlp_api.gpu.model_memory import find_model_memory
from mlp_api.storage.hugging_face import HuggingFace
from mlp_api.storage.mlflow import MLflow
from mlp_api.storage.object_store import ObjectStore
from mlp_core import config
from mlp_core.endpoint_spec import ServingOptions
from mlp_core.gpu_share import colocated_vllm_share, training_memory_bytes, with_served_length
from mlp_core.pipeline_request.schema import PipelineRequest
from mlp_core.settings import Settings


def pin_served_lengths(
    request: PipelineRequest,
    token: str | None,
    hugging_face: HuggingFace,
    model_registry: MLflow,
    object_store: ObjectStore,
    settings: Settings,
) -> None:
    """Pins the `max_model_len` of each step's own vLLM, keeping what the user entered."""
    served = []
    if request.distill and not request.distill.api_url:
        served.append((request.distill, request.distill.teacher))
    if request.evaluate:
        served.append((request.evaluate, request.evaluate.model))
    for stage, model in served:
        memory = find_model_memory(
            model_behind_output(request, model), token, hugging_face, model_registry, object_store
        )
        stage.serving = with_served_length(stage.serving or ServingOptions(), memory, settings)


def model_behind_output(request: PipelineRequest, model: str) -> str:
    """The model a Stage's output is sized as, since it doesn't exist yet; else the model itself."""
    if model == config.QUANTIZE_OUTPUT:
        model = request.quantize.model
    if model == config.FINETUNE_OUTPUT:
        model = request.finetune.starting_model
    return model


def training_memory_warning(state, request: PipelineRequest, token: str | None) -> str | None:
    """Says so if the largest training step likely needs more memory than it may take, if known."""
    # 1. What a step may take of the GPU.
    steps, gpu = training_steps(request), find_gpu(state.cluster)
    if gpu is None or not steps:
        return None
    available = state.settings.gpu_max_utilization * gpu.memory_bytes

    # 2. What the largest one needs; several often read the same model.
    weights_of = cache(
        lambda model: (
            find_model_memory(
                model, token, state.hugging_face, state.model_registry, state.object_store
            ).weights_bytes
        )
    )
    needs = []
    for model, method, teacher, colocated in steps:
        weights, teacher_weights = weights_of(model), weights_of(teacher) if teacher else 0
        if weights is not None and teacher_weights is not None:
            need = training_memory_bytes(weights, method, teacher_weights, state.settings)
            needs.append(need + colocated * gpu.memory_bytes)

    # 3. The warning.
    need = max(needs, default=0)
    if need <= available:
        return None
    gib = config.QUANTITY_SUFFIXES["Gi"]
    return config.TRAINING_MEMORY_WARNING.format(
        need=round(need / gib), available=round(available / gib)
    )


def training_steps(request: PipelineRequest) -> list[tuple[str, str | None, str | None, float]]:
    """Each training step's model, method, Teacher and the share its colocated vLLM takes."""
    sweep, finetune = request.sweep, request.finetune
    steps = []
    if sweep:
        steps.append((sweep.model, sweep.method, sweep.teacher, colocated_vllm_share(sweep)))
    for phase in finetune.phases if finetune else []:
        colocated = colocated_vllm_share(phase)
        steps.append((finetune.starting_model, phase.method, phase.teacher, colocated))
    for stage in (request.quantize, request.speculate):
        if stage:
            steps.append((model_behind_output(request, stage.model), None, None, 0))
    return steps
