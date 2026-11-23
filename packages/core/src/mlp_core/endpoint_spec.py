import json
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mlp_core.config import (
    ENDPOINT_NAME_MAX_LENGTH,
    HARNESS_LIMITS,
    HARNESS_NAME_MAX_LENGTH,
    HARNESS_NAME_PATTERN,
    SERVING_GPU_MEMORY_UTILIZATION,
    SERVING_MAX_NUM_SEQS,
    SPECULATIVE_METHODS,
    SPECULATIVE_TOKENS,
    VLLM_GPU_SHARE_HINT,
    VLLM_LORA_RANKS,
    VLLM_TOOL_PARSERS,
)
from mlp_core.pipeline_request.references import BaseModelReference, ModelReference

# Names the Endpoint's Kubernetes objects and its URL, so it must be a DNS label.
ENDPOINT_NAME_PATTERN = r"[a-z0-9]([a-z0-9-]*[a-z0-9])?"
EndpointName = Annotated[
    str, Field(pattern=f"^{ENDPOINT_NAME_PATTERN}$", max_length=ENDPOINT_NAME_MAX_LENGTH)
]


class ServingOptions(BaseModel):
    """The curated serving options; GPUs come from platform settings, never from here."""

    # A field's docstring is its `description` in the published schema.
    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    max_model_len: int | None = Field(None, gt=0)
    """The longest prompt plus reply, in tokens; when left empty, the model's limit up to 32768."""
    prefix_caching: bool = True
    """Reuses the work on prompt beginnings seen before, e.g. a shared system prompt."""
    dtype: Literal["auto", "half", "float16", "bfloat16", "float32"] | None = "auto"
    """The number format of weights and activations; `auto` takes the model's."""
    gpu_memory_utilization: float | None = Field(
        None, gt=0, le=1, title="GPU Share", description=VLLM_GPU_SHARE_HINT
    )
    max_num_seqs: int | None = Field(SERVING_MAX_NUM_SEQS, gt=0)
    """Requests generated at once; more wait."""
    max_num_batched_tokens: int | None = Field(None, gt=0)
    """Tokens computed in one step: higher speeds up long prompts, lower keeps replies flowing."""
    async_scheduling: bool | None = None
    """Plans the next step while the GPU computes, for lower latency."""
    kv_cache_dtype: Literal["auto", "fp8", "fp8_e4m3", "fp8_e5m2"] | None = "auto"
    """The number format of the KV cache; `fp8` fits twice the requests at a small quality cost."""
    tool_parser: Literal[VLLM_TOOL_PARSERS] | None = None
    """How tool calls are read from replies; vLLM reads it from the model when left empty."""


def serving_share(serving: ServingOptions | None) -> float:
    """The GPU Share of a vLLM: the memory its serving options let it take, else the fixed one."""
    share = serving.gpu_memory_utilization if serving else None
    return SERVING_GPU_MEMORY_UTILIZATION if share is None else share


def without_stored_quantization(stored: dict) -> dict:
    """A stored spec or Pipeline Request without the since removed `quantization` serving option."""
    # Stops at lists: they hold Phases and Tools, whose free-form settings aren't serving options.
    return {
        key: without_stored_quantization(value) if isinstance(value, dict) else value
        for key, value in stored.items()
        if key != "quantization"
    }


class Speculative(BaseModel):
    """Speculative decoding: `ngram` drafts from the context; a Speculator only for the pinned model
    it was trained for."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    method: Literal[tuple(SPECULATIVE_METHODS)]
    """`ngram` drafts from the context; the others with a draft model or a Speculator."""
    model: BaseModelReference | ModelReference | None = None
    """A Speculator trained for the served model, or a small model for `draft`."""
    num_speculative_tokens: int = Field(SPECULATIVE_TOKENS, gt=0, title="Draft tokens")
    """Tokens drafted per step: more speed up predictable text and waste work on the rest."""
    prompt_lookup_min: int | None = Field(None, gt=0)
    """The fewest last tokens `ngram` looks up in the context."""
    prompt_lookup_max: int | None = Field(None, gt=0)
    """The most last tokens `ngram` looks up in the context."""

    @model_validator(mode="after")
    def check_method(self) -> "Speculative":
        ngram = self.method == "ngram"
        if ngram and self.model:
            raise ValueError("`ngram` drafts from the context; leave out `model`")
        if not ngram and not self.model:
            raise ValueError(f"`{self.method}` drafts with a model; name it in `model`")
        if not ngram and (self.prompt_lookup_min or self.prompt_lookup_max):
            raise ValueError("`prompt_lookup_min` and `prompt_lookup_max` are for `ngram` only")
        return self


HarnessName = Annotated[
    str, Field(pattern=HARNESS_NAME_PATTERN, max_length=HARNESS_NAME_MAX_LENGTH)
]


class HarnessLimits(BaseModel):
    """What one request may use, its Subagents included; hitting one answers HTTP 422."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    model_calls: int = Field(HARNESS_LIMITS["model_calls"], gt=0)
    """Calls to the model."""
    tool_calls: int = Field(HARNESS_LIMITS["tool_calls"], gt=0)
    """Calls to Harness tools."""
    tokens: int = Field(HARNESS_LIMITS["tokens"], gt=0)
    """Prompt and answer tokens of every model call."""
    subagent_depth: int = Field(HARNESS_LIMITS["subagent_depth"], ge=0)
    """How deep Subagents may start Subagents of their own."""


class HarnessOptions(BaseModel):
    """What the Endpoint Proxy runs around the model; changeable while the Endpoint runs."""

    model_config = ConfigDict(extra="forbid", use_attribute_docstrings=True)

    system_prompt: str = ""
    """Put before every chat's messages."""
    harnesses: list[HarnessName] = []
    """The Harnesses run around the model, in this order."""
    harness_limits: HarnessLimits = HarnessLimits()
    """What one request may use."""


class EndpointSpec(ServingOptions, HarnessOptions):
    model: BaseModelReference | ModelReference
    """The Model Version or Base Model to serve."""
    speculative: Speculative | None = None
    """How the Endpoint drafts tokens to speed up decoding."""


@dataclass(frozen=True)
class VllmModel:
    """Where vLLM finds the model: a directory, or a Hugging Face repo at a cached revision."""

    path: str
    revision: str | None = None
    adapter_path: str | None = None
    adapter_rank: int | None = None
    # The parser the model's `model_type` maps to; None serves it without tool calling.
    tool_parser: str | None = None
    # Endpoints only: splits the model's thinking into `reasoning_content`.
    reasoning_parser: str | None = None
    # Where vLLM finds the speculative `model`, if one drafts.
    drafter_path: str | None = None
    drafter_revision: str | None = None


# Options whose vLLM flag has another name than the option.
VLLM_FLAGS = {"prefix_caching": "enable-prefix-caching"}


def vllm_args(
    spec: ServingOptions,
    model: VllmModel,
    served_name: str,
    speculative: Speculative | None = None,
) -> list[str]:
    """The `vllm serve` arguments for the spec, shared by Endpoints, `evaluate` and Teachers."""
    # 1. The model, which clients call `served_name`; an Adapter takes the name from its base.
    base_name = f"{served_name}-base" if model.adapter_path else served_name
    args = [model.path, "--served-model-name", base_name]
    # `evaluate` runs lm-eval against vLLM, and it tokenizes through vLLM's tokenizer endpoints.
    args.append("--enable-tokenizer-info-endpoint")
    if model.revision:
        args += ["--revision", model.revision, "--tokenizer-revision", model.revision]
    if model.adapter_path:
        rank = min(r for r in VLLM_LORA_RANKS if r >= model.adapter_rank)
        lora = f"{served_name}={model.adapter_path}"
        args += ["--enable-lora", "--lora-modules", lora, "--max-lora-rank", str(rank)]

    # 2. The serving options that are set; a boolean one is switched on or off explicitly.
    not_vllm = {"model", "tool_parser", "speculative", *HarnessOptions.model_fields}
    options = spec.model_dump(exclude=not_vllm, exclude_none=True)
    # Leaving out the flag would give vLLM's 0.9, far more than the GPU Share it requests.
    options["gpu_memory_utilization"] = serving_share(spec)
    for option, value in options.items():
        flag = VLLM_FLAGS.get(option, option.replace("_", "-"))
        if isinstance(value, bool):
            args.append(f"--{flag}" if value else f"--no-{flag}")
        else:
            args += [f"--{flag}", str(value)]

    # 3. Tool calling (#16) and reasoning, whenever a parser is known.
    tool_parser = spec.tool_parser or model.tool_parser
    if tool_parser:
        args += ["--enable-auto-tool-choice", "--tool-call-parser", tool_parser]
    if model.reasoning_parser:
        args += ["--reasoning-parser", model.reasoning_parser]

    # 4. Speculative decoding, an Endpoint option only.
    if speculative:
        args += ["--speculative-config", json.dumps(speculative_config(speculative, model))]
    return args


def speculative_config(speculative: Speculative, model: VllmModel) -> dict:
    """vLLM's speculative config for the method, drafting with the model vLLM finds."""
    settings = speculative.model_dump(exclude={"method", "model"}, exclude_none=True)
    drafter = {"model": model.drafter_path, "revision": model.drafter_revision}
    drafter = {key: value for key, value in drafter.items() if value}
    return {**SPECULATIVE_METHODS[speculative.method], **drafter, **settings}
