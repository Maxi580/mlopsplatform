import os

from mlp_core import config
from mlp_core.gpu_share import colocated_vllm_share
from mlp_core.pipeline_request.schema import PhaseConfiguration


def cap_gpu_memory(phase: PhaseConfiguration | None = None) -> None:
    """Keeps this process's PyTorch to the step's GPU Share; call it before any model loads."""
    # 1. Colocated vLLM takes its memory out of the same share.
    share = step_gpu_share()
    vllm = colocated_vllm_share(phase) if phase else 0
    if share <= vllm:
        raise SystemExit(
            f"A step may take {share} of the GPU's memory, which leaves none for training beside "
            f"colocated vLLM's vllm_gpu_memory_utilization of {vllm}; lower it."
        )

    # 2. The limit is per process, and vLLM allocates inside this one, so it holds both.
    import torch

    torch.cuda.set_per_process_memory_fraction(share)


def step_gpu_share() -> float:
    """The share of the GPU's memory the step may take, which leaves a small reserve."""
    return float(os.environ[config.GPU_SHARE_ENV])
