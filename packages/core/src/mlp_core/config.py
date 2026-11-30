import re
from datetime import timedelta
from pathlib import Path

from mlp_core import api_paths

# Pipeline Request
# JSON Schemas of the TRL/PEFT config classes, written by generate_trainer_configs.py.
TRAINER_CONFIGS_DIRECTORY = Path(__file__).parent / "pipeline_request" / "trainer_configs"
# SHA-256 of each chat template TRL trains with a version of its own that marks assistant turns.
TRAINING_CHAT_TEMPLATES = TRAINER_CONFIGS_DIRECTORY / "TrainingChatTemplates.json"
# Marks a template's assistant turns, which `assistant_only_loss` needs; TRL checks the same.
GENERATION_MARKER = re.compile(r"\{%-?\s*generation\s*-?%\}")
# The README carries the same text.
ASSISTANT_ONLY_LOSS_INFOBOX = (
    "Off: the model learns from every token of a conversation, including what the user wrote, so "
    "it also learns to imitate users and tool results. On: only the assistant's replies count "
    "towards the loss; everything else is context it reads but isn't graded on. Turn it on for "
    "chat and instruction tuning where the user turns aren't text you want the model to produce. "
    "Leave it off to teach the model the whole conversation style, or when your data is mostly "
    "assistant text anyway. Requires a chat template that marks assistant turns (checked at "
    "submit on the `hf` backend)."
)
# The README carries the same text.
REWARDS_INFOBOX = (
    "grpo and rloo only. Each reward has a name, a weight and Python `source` that defines "
    "`def reward(sample, item)`, returning a float (higher is better) or None where it doesn't "
    'apply. `sample["output_text"]` is the reply the model wrote and `sample["output_tools"]` the '
    "tool calls in it; `item` is the Dataset row, so it can read extra columns such as `answer`. "
    "For every prompt the model writes several completions, and every reward scores each one in "
    "the Sandbox: the Python standard library only, no network, within the Sandbox's time and "
    "memory limits. A reward that raises or times out scores 0.0 and counts towards "
    "rewards/<name>/errors. The model learns from the sum of each reward times its weight. "
    'Example: def reward(sample, item): return float(item["answer"] in sample["output_text"])'
)
# Caps a reward's `source`, which travels inside the Pipeline Request.
REWARD_SOURCE_MAX_LENGTH = 2**16
# Every algorithm's blocked settings: where outputs go, where they are logged, how they are
# checkpointed, and what could ask for remote code.
BLOCKED_TRAINER_SETTINGS = (
    "output_dir",
    "report_to",
    "logging_dir",
    "save_strategy",
    "save_steps",
    "save_total_limit",
    "resume_from_checkpoint",
    "push_to_hub",
    "hub_model_id",
    "hub_strategy",
    "hub_token",
    "hub_private_repo",
    "model_init_kwargs",
    "trust_remote_code",
)
# What the platform sets for every algorithm: it saves Checkpoints itself, every
# checkpoint_minutes, keeping only the newest on disk.
TRAINER_PLATFORM_SETTINGS = {
    "report_to": ["mlflow"],
    "save_strategy": "no",
    "save_total_limit": 1,
    "disable_tqdm": True,
}
# Online RL generates its rollouts on vLLM in the Phase's own pod and GPUs (#19), and weighs its
# rewards as the Phase's `rewards` say.
RL_PLATFORM_SETTINGS = {**TRAINER_PLATFORM_SETTINGS, "use_vllm": True, "vllm_mode": "colocate"}
RL_BLOCKED_SETTINGS = (
    *BLOCKED_TRAINER_SETTINGS,
    "vllm_mode",
    "vllm_server_base_url",
    "vllm_server_host",
    "vllm_server_port",
    "vllm_server_timeout",
    "vllm_group_port",
    "reward_weights",
)
# The settings a Phase trains with where it names none, tuned for LoRA training of a 1-8B model.
# Validation fills them in, and the published schema shows them per algorithm.
PHASE_DEFAULTS = {"lr_scheduler_type": "cosine", "bf16": True}
SFT_DEFAULTS = {
    "learning_rate": 2e-4,
    "num_train_epochs": 3,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "max_length": 2048,
    "warmup_steps": 0.03,
    **PHASE_DEFAULTS,
}
PREFERENCE_DEFAULTS = {
    "learning_rate": 5e-6,
    "num_train_epochs": 1,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "max_length": 2048,
    "warmup_steps": 0.1,
    **PHASE_DEFAULTS,
    "beta": 0.1,
}
DISTILLATION_DEFAULTS = {
    "learning_rate": 2e-5,
    "num_train_epochs": 1,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "max_completion_length": 1024,
    "warmup_steps": 0.1,
    **PHASE_DEFAULTS,
}
RL_DEFAULTS = {
    "learning_rate": 2e-6,
    "num_train_epochs": 1,
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "max_completion_length": 1024,
    "warmup_steps": 0.1,
    **PHASE_DEFAULTS,
    "num_generations": 8,
    "vllm_gpu_memory_utilization": 0.3,
}
# The settings a form shows directly for every algorithm, its length setting after the batch; the
# rest of its TRL config is one click away.
SHOWN_SETTINGS = (
    "learning_rate",
    "num_train_epochs",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "warmup_steps",
    "lr_scheduler_type",
    "weight_decay",
    "max_grad_norm",
    "bf16",
    "seed",
)
# A new Adapter's settings where the Phase names none; RL trains with no dropout.
LORA_DEFAULTS = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "target_modules": "all-linear"}
RL_LORA_DEFAULTS = {**LORA_DEFAULTS, "lora_dropout": 0.0}
# Phase algorithm -> its TRL trainer, row formats, required length setting, blocked settings, what
# the platform sets, the defaults of its own and its Adapter's settings, the settings a form shows
# directly besides SHOWN_SETTINGS, and the metrics a Sweep may optimize, the first by default:
# `eval_` ones are measured on its held-out rows after training, the others are the last value
# training logged.
ALGORITHMS = {
    "sft": {
        "trainer": "SFTTrainer",
        "config": "SFTConfig",
        "row_formats": ("messages", "prompt_completion", "text"),
        "length_setting": "max_length",
        # Could swap the Base Model's chat template (#16).
        "blocked_settings": (*BLOCKED_TRAINER_SETTINGS, "chat_template_path"),
        "platform_settings": TRAINER_PLATFORM_SETTINGS,
        "default_settings": SFT_DEFAULTS,
        "shown_settings": ("assistant_only_loss", "packing"),
        "default_lora": LORA_DEFAULTS,
        "learns_from_teacher": False,
        "learns_from_rewards": False,
        "objectives": ("eval_loss", "eval_mean_token_accuracy"),
        "goal": "minimize",
    },
    "dpo": {
        "trainer": "DPOTrainer",
        "config": "DPOConfig",
        "row_formats": ("preference",),
        "length_setting": "max_length",
        "blocked_settings": BLOCKED_TRAINER_SETTINGS,
        "platform_settings": TRAINER_PLATFORM_SETTINGS,
        "default_settings": PREFERENCE_DEFAULTS,
        "shown_settings": ("beta", "loss_type"),
        "default_lora": LORA_DEFAULTS,
        "learns_from_teacher": False,
        "learns_from_rewards": False,
        "objectives": ("eval_loss", "eval_rewards/accuracies", "eval_rewards/margins"),
        "goal": "minimize",
    },
    "kto": {
        "trainer": "KTOTrainer",
        "config": "KTOConfig",
        "row_formats": ("unpaired_preference",),
        "length_setting": "max_length",
        "blocked_settings": BLOCKED_TRAINER_SETTINGS,
        "platform_settings": TRAINER_PLATFORM_SETTINGS,
        "default_settings": PREFERENCE_DEFAULTS,
        "shown_settings": ("beta", "desirable_weight", "undesirable_weight"),
        "default_lora": LORA_DEFAULTS,
        "learns_from_teacher": False,
        "learns_from_rewards": False,
        "objectives": ("eval_loss",),
        "goal": "minimize",
    },
    # The Student generates its own completions to the prompts, which the Teacher scores.
    "distillation": {
        "trainer": "DistillationTrainer",
        "config": "DistillationConfig",
        "row_formats": ("prompt_only",),
        "length_setting": "max_completion_length",
        # The Phase's `teacher` names the Teacher; the trainer image has no vLLM to generate with.
        "blocked_settings": (
            *BLOCKED_TRAINER_SETTINGS,
            "teacher_model_name_or_path",
            "teacher_model_revision",
            "teacher_model_init_kwargs",
            "use_vllm",
        ),
        "platform_settings": TRAINER_PLATFORM_SETTINGS,
        "default_settings": DISTILLATION_DEFAULTS,
        "shown_settings": ("beta", "temperature"),
        "default_lora": LORA_DEFAULTS,
        "learns_from_teacher": True,
        "learns_from_rewards": False,
        "objectives": ("eval_loss",),
        "goal": "minimize",
    },
    # Online RL: the model writes completions to each prompt, which the Phase's rewards score.
    "grpo": {
        "trainer": "GRPOTrainer",
        "config": "GRPOConfig",
        "row_formats": ("prompt_only",),
        "length_setting": "max_completion_length",
        "blocked_settings": RL_BLOCKED_SETTINGS,
        "platform_settings": RL_PLATFORM_SETTINGS,
        "default_settings": RL_DEFAULTS,
        "shown_settings": (
            "num_generations",
            "beta",
            "loss_type",
            "temperature",
            "epsilon",
            "vllm_gpu_memory_utilization",
        ),
        "default_lora": RL_LORA_DEFAULTS,
        "learns_from_teacher": False,
        "learns_from_rewards": True,
        "objectives": ("reward", "eval_reward"),
        "goal": "maximize",
    },
    "rloo": {
        "trainer": "RLOOTrainer",
        "config": "RLOOConfig",
        "row_formats": ("prompt_only",),
        "length_setting": "max_completion_length",
        "blocked_settings": RL_BLOCKED_SETTINGS,
        "platform_settings": RL_PLATFORM_SETTINGS,
        "default_settings": {**RL_DEFAULTS, "beta": 0.05},
        "shown_settings": (
            "num_generations",
            "beta",
            "temperature",
            "epsilon",
            "vllm_gpu_memory_utilization",
        ),
        "default_lora": RL_LORA_DEFAULTS,
        "learns_from_teacher": False,
        "learns_from_rewards": True,
        "objectives": ("reward", "eval_reward"),
        "goal": "maximize",
    },
}
# Training backend -> Phase algorithm -> the weight methods it trains it with; validation rejects
# every other combination, with no fallback to another backend (#23).
WEIGHT_METHODS = ("lora", "qlora", "full")
ADAPTER_METHODS = ("lora", "qlora")
BACKENDS = {
    # Online RL generates on vLLM, which loads no bitsandbytes 4-bit model since 0.30: no `qlora`.
    "hf": {
        **dict.fromkeys(ALGORITHMS, WEIGHT_METHODS),
        "grpo": ("lora", "full"),
        "rloo": ("lora", "full"),
    },
    # Its vLLM shares weights with LoRA Adapters only, and it loads no Teacher.
    "unsloth": {
        "sft": WEIGHT_METHODS,
        "dpo": WEIGHT_METHODS,
        "kto": WEIGHT_METHODS,
        "grpo": ("lora",),
        "rloo": ("lora",),
    },
}
# LoraConfig settings the platform sets.
LORA_CONFIG = "LoraConfig"
# The platform sets `task_type`; PEFT wants the others as dataclasses, not dicts (#79).
BLOCKED_LORA_SETTINGS = ("task_type", "runtime_config", "velora_config")
SHOWN_LORA_SETTINGS = ("r", "lora_alpha", "lora_dropout", "target_modules")
# Forms leave out what an Adapter vLLM serves can't have; merged, the API still takes them.
HIDDEN_LORA_SETTINGS = ("use_dora", "modules_to_save", "bias")
LORA_PLATFORM_SETTINGS = {"task_type": "CAUSAL_LM"}
# The largest Adapter rank vLLM serves; an Adapter merged into full weights may be larger.
MAX_LORA_RANK = 512
# How `qlora` loads the base it trains an Adapter on: 4-bit NF4, computing in bfloat16.
QLORA_QUANTIZATION = {
    "load_in_4bit": True,
    "bnb_4bit_quant_type": "nf4",
    "bnb_4bit_compute_dtype": "bfloat16",
    "bnb_4bit_use_double_quant": True,
}
# Base Model `model_type` -> vLLM's tool-call parser for it (#16); other models serve without tools.
TOOL_PARSERS = {
    "qwen2": "hermes",
    "qwen2_moe": "hermes",
    "qwen3": "hermes",
    "qwen3_moe": "hermes",
    "llama": "llama3_json",
    "mistral": "mistral",
}
# Base Model `model_type` -> the parser that splits an Endpoint's reasoning into
# `reasoning_content`; other models keep their thinking inside the content.
REASONING_PARSERS = {"qwen3": "qwen3", "qwen3_moe": "qwen3"}
# The tool-call parsers built into the pinned vLLM; no parser plugins are allowed (#16).
VLLM_TOOL_PARSERS = (
    "deepseek_v3",
    "deepseek_v31",
    "glm45",
    "granite",
    "granite-20b-fc",
    "hermes",
    "hunyuan_a13b",
    "internlm",
    "jamba",
    "kimi_k2",
    "llama3_json",
    "llama4_json",
    "llama4_pythonic",
    "minimax",
    "mistral",
    "openai",
    "phi4_mini_json",
    "pythonic",
    "qwen3_coder",
    "qwen3_xml",
    "seed_oss",
    "step3",
    "xlam",
)
# The `--max-lora-rank` values vLLM accepts; an Adapter is served with the smallest that fits.
VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)
# Always run in this order.
STAGES = ("distill", "sweep", "finetune", "quantize", "speculate", "evaluate")
# Names the best parameters the Pipeline's `sweep` step found.
SWEEP_OUTPUT = "@sweep"
# `sweep` holds out this share of the Dataset's rows to measure its objective on, unless it names
# an `eval_dataset`; the split and the samplers are seeded, so a rerun tries the same Trials.
SWEEP_EVAL_SPLIT = 0.1
SWEEP_SEED = 42
SWEEP_SAMPLERS = ("tpe", "random", "grid")
SWEEP_TRIALS = 10
# Names the Model Version the Pipeline's last Phase registers.
FINETUNE_OUTPUT = "@finetune"
# Names the Distillation Dataset Version the Pipeline's `distill` step registers.
DISTILL_OUTPUT = "@distill"
# Names the quantized Model Version the Pipeline's `quantize` step registers.
QUANTIZE_OUTPUT = "@quantize"
# Quantization scheme -> the llm-compressor modifiers that apply it, in order, as a recipe names
# them; `quantize` adds the block's `ignore` to each one with a `scheme`.
QUANTIZATION_SCHEMES = {
    "fp8-dynamic": {"QuantizationModifier": {"targets": ["Linear"], "scheme": "FP8_DYNAMIC"}},
    "w4a16-gptq": {"GPTQModifier": {"targets": ["Linear"], "scheme": "W4A16"}},
    "w4a16-awq": {
        "AWQModifier": {"duo_scaling": "both"},
        "QuantizationModifier": {"targets": ["Linear"], "scheme": "W4A16_ASYM"},
    },
    # SmoothQuant first moves activation outliers into the weights, so 8-bit activations hold up.
    "w8a8-int8": {
        "SmoothQuantModifier": {"smoothing_strength": 0.8},
        "GPTQModifier": {"targets": ["Linear"], "scheme": "W8A8"},
    },
    # 4-bit weights and activations; only Blackwell computes in FP4, other GPUs unpack the weights.
    "nvfp4-gptq": {"GPTQModifier": {"targets": ["Linear"], "scheme": "NVFP4"}},
}
# By form field, the options the acceleration benchmark measured with their results; forms say
# any other option was not measured.
ACCELERATION_BENCHMARK = Path(__file__).parent / "acceleration_benchmark.json"
# Its scales come from the weights alone; every other scheme calibrates on Dataset rows.
UNCALIBRATED_SCHEMES = ("fp8-dynamic",)
# Needs no calibration rows, and recent GPUs run it natively.
QUANTIZATION_SCHEME = "fp8-dynamic"
QUANTIZE_IGNORE = ["lm_head"]
CALIBRATION_SAMPLES = 512
CALIBRATION_MAX_LENGTH = 2048
CALIBRATION_ROW_FORMATS = ("messages", "text")
# `quantize` calibrates on `samples` rows drawn at random, the same ones each run.
CALIBRATION_SHUFFLE_SEED = 42
# The default calibration Dataset, which install.sh registers from these Hugging Face rows (#43).
CALIBRATION_DATASET = "llm-compression-calibration"
CALIBRATION_SOURCE = {
    "repo": "neuralmagic/LLM_compression_calibration",
    "commit": "85e4a40773bf4cbc9dc17d6c63ee69ccd8390b6d",
    "file": "calibration.json.gz",
}
# The Speculator types `speculate` trains with `speculators`, each served with its own method.
SPECULATORS = ("eagle3", "dflash", "dspark", "peagle")
# A Pipeline's Speculators are versions of the Registered Model `<pipeline>-speculator`.
SPECULATOR_MODEL_NAME = "{pipeline}-speculator"
# `speculate` defaults: conversations, tokens per conversation, epochs, learning rate, and the
# tokens the Speculator may propose, picked by frequency.
SPECULATE_SAMPLES = 1000
SPECULATE_SEQ_LENGTH = 8192
SPECULATE_EPOCHS = 5
SPECULATE_LEARNING_RATE = 1e-4
SPECULATE_DRAFT_VOCAB_SIZE = 32000
SPECULATE_ROW_FORMATS = ("messages",)
# Where `speculators` training points at the epoch it kept as its best.
SPECULATE_BEST_CHECKPOINT = "checkpoint_best"
# What the `speculators` launcher sets: the endpoint the hidden-state connector is reached through,
# and few BLAS threads per process, so they don't crowd vLLM off the cores.
SPECULATE_ENVIRONMENT = {
    "VLLM_ENABLE_SCALE_OUT_ENDPOINTS": "1",
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "RAYON_NUM_THREADS": "2",
}
# Endpoint speculative method -> its vLLM speculative config; P-EAGLE drafts its tokens at once.
SPECULATIVE_METHODS = {
    "ngram": {"method": "ngram"},
    "draft": {"method": "draft_model"},
    "eagle3": {"method": "eagle3"},
    "dflash": {"method": "dflash"},
    "dspark": {"method": "dspark"},
    "peagle": {"method": "eagle3", "parallel_drafting": True},
}
SPECULATIVE_TOKENS = 3
# Where forms start for a serving option that doesn't depend on the model: vLLM's own default.
SERVING_MAX_NUM_SEQS = 256
# vLLM's GPU Share if a size is unknown, as its own 0.9 would leave a shared GPU no room.
SERVING_GPU_MEMORY_UTILIZATION = 0.3
# The same for the Stages that hold the Pipeline's `gpu_share`.
GPU_SHARE = 0.5
TRAINING_STAGES = ("sweep", "finetune", "quantize", "speculate")
# What a GPU Share field says, by what holds the share; the published schema and the CLI show them.
VLLM_GPU_SHARE_HINT = (
    "Share of this GPU's memory to reserve, calculated from the model. Too low and it fails at "
    "start with a message; higher allows more requests at once but leaves less room for other jobs."
)
GPU_SHARE_LEFT_OUT_HINT = "Left out, the stored one stays."
TRAINING_GPU_SHARE_HINT = (
    "Share of this GPU's memory to reserve, calculated from the model. Too low and it fails with a "
    "message when it runs out; higher leaves less room for other jobs."
)
# The config.json values vLLM takes the model's limit from, the lowest counting.
VLLM_MAX_LENGTH_KEYS = (
    "max_position_embeddings",
    "n_positions",
    "max_seq_len",
    "seq_length",
    "max_target_positions",
    "max_sequence_length",
    "max_seq_length",
    "n_ctx",
)
# The files a Model Version or Base Model keeps its weights in.
WEIGHTS_INDEX_FILE = "model.safetensors.index.json"
WEIGHTS_FILE = "model.safetensors"
ADAPTER_WEIGHTS_FILE = "adapter_model.safetensors"
# Tells a step its GPU Share; unset while GPU sharing is off.
GPU_SHARE_ENV = "GPU_SHARE"
# Secret slot -> the environment variable of the steps that receive it. The API adds
# `step_token` itself, for the `distill` and `sweep` steps to call the API with.
SECRET_ENV_VARS = {
    "hf_token": "HF_TOKEN",
    "teacher_api_key": "MLP_TEACHER_API_KEY",
    "step_token": "MLP_STEP_TOKEN",
}
# How long a step waits for the API, e.g. to register its Dataset.
STEP_REQUEST_TIMEOUT = timedelta(minutes=5)
# Where steps mount the Model Cache; the Hugging Face cache lives inside it.
MODEL_CACHE_PATH = "/model-cache"
# The Kubernetes resource the NVIDIA device plugin offers GPUs, or their slices, as.
GPU_RESOURCE = "nvidia.com/gpu"
# Kueue admits a pod or Deployment with this label once it fits the queue's quota.
QUEUE_NAME_LABEL = "kueue.x-k8s.io/queue-name"
# KFP's own object store keys in its namespace, which install.sh fills with the platform's keys.
OBJECT_STORE_SECRET = "mlpipeline-minio-artifact"
OBJECT_STORE_SECRET_ENV_VARS = {
    "accesskey": "AWS_ACCESS_KEY_ID",
    "secretkey": "AWS_SECRET_ACCESS_KEY",
}

# API
MIN_PASSWORD_LENGTH = 12
SESSION_COOKIE = "mlp_session"
TOKEN_LIFETIME = timedelta(hours=12)
JWT_ALGORITHM = "HS256"
# Marks a step token: it only reaches its Pipeline's step routes, and lives as long as Secrets do.
STEP_TOKEN_CLAIM = "pipeline_step"
MAX_FAILED_LOGINS = 5
FAILED_LOGIN_WINDOW = timedelta(minutes=15)
# Logging out clears an expired session cookie too.
PUBLIC_PATHS = {
    api_paths.HEALTH,
    api_paths.LOGIN,
    api_paths.LOGOUT,
    api_paths.VERIFY_ENDPOINT_KEY,
    api_paths.VERIFY_ROUTER_KEY,
}
DEFAULT_HF_REVISION = "main"
# Shorter Secret values would match ordinary request strings.
MIN_SECRET_LENGTH = 8
HF_TOKEN_PATTERN = re.compile(r"hf_[A-Za-z0-9]{30,}")
DOWNLOAD_URL_LIFETIME = timedelta(hours=1)
# Long enough to upload a large model over a slow line.
UPLOAD_URL_LIFETIME = timedelta(hours=24)
# How many addresses keep a client for signing URLs; a client takes a moment to create.
PUBLIC_S3_CLIENTS_KEPT = 8
# Where the API sends a browser without login; the Web UI is served under /ui/.
WEB_UI_LOGIN_URL = "/ui/login"

# Pipelines
# Every Pipeline's Owner while the shared account is the only user.
OWNER = "shared"
PIPELINE_SECRET_NAME = "pipeline-{id}"
# Marks the Secrets the platform created, so the backstop sweep never touches others.
PIPELINE_SECRET_LABEL = "mlp-pipeline-secret"
# Kubeflow run state -> Pipeline status; other states count as pending.
PIPELINE_STATUSES = {
    "PENDING": "pending",
    "RUNNING": "running",
    "PAUSED": "running",
    "CANCELING": "running",
    "SUCCEEDED": "succeeded",
    "FAILED": "failed",
    "SKIPPED": "failed",
    "CANCELED": "cancelled",
}
FINISHED_STATUSES = ("succeeded", "failed", "cancelled")
RESUMABLE_STATUSES = ("failed", "cancelled")
# Where each Phase keeps its newest Checkpoint in the platform bucket, by Pipeline and Phase index.
CHECKPOINTS_PREFIX = "checkpoints/"
# Uploaded last, so a Checkpoint holding it arrived whole.
CHECKPOINT_COMPLETE_FILE = "trainer_state.json"
WAITING_FOR_GPU = "waiting for GPU"
# An Endpoint in these hasn't failed or answered yet.
ENDPOINT_STARTING_STATUSES = ("pending", WAITING_FOR_GPU)
# What the cluster reports of an Endpoint in CrashLoopBackOff; never stored, it is then `failed`.
ENDPOINT_CRASHING = "crashing"
# The container of a Kubeflow step that runs its command.
STEP_CONTAINER = "main"
# How far back a log may hold an out-of-memory error, tracebacks following it, and what is shown.
FAILURE_SEARCHED_LINES = 200
FAILURE_SHOWN_LINES = 15
FAILURE_SHOWN_CHARACTERS = 4000
# Log pattern -> message, first match wins; a reward's `ran out of memory` is the Sandbox's.
GPU_MEMORY_FAILURES = (
    (
        re.compile(r"free memory.*less than desired", re.IGNORECASE),
        "Not enough memory left on the GPU right now, including memory other programs use. Stop "
        "something, then {retry}.",
    ),
    (
        re.compile(r"no available memory for the cache blocks", re.IGNORECASE),
        "This GPU Share is too small for the model. {retry} with a larger one.",
    ),
    (
        re.compile(r"to serve at least one request", re.IGNORECASE),
        "This GPU Share can't hold one request of `max_model_len`. {retry} with a larger one or a "
        "lower `max_model_len`.",
    ),
    (
        re.compile(
            r"init_free_memory\s*>=\s*free_gpu_memory|error in memory profiling"
            r"|releas.*memory.*profiling|memory.*releas.*profiling",
            re.IGNORECASE,
        ),
        "Another job released memory while this one was starting. {retry} it.",
    ),
    (
        re.compile(r"(?<!ran )out[ _]?of[ _]?(gpu[ _]?)?memory", re.IGNORECASE),
        "Out of GPU memory. Raise the GPU Share, stop something else, or use a smaller model or "
        "batch.",
    ),
)
NO_LOG_FAILURE = "Failed without a log left to explain why."
RUN_DELETED_FAILURE = "Its Kubeflow run was deleted."
UNSUBMITTED_FAILURE = "The API restarted before its Kubeflow run was submitted."
RECONCILE_INTERVAL = timedelta(seconds=10)
# Backstop for Secrets the reconciler missed, e.g. while the API was down.
SECRET_MAX_AGE = timedelta(hours=48)
# The KFP UI's run page, behind the platform's /pipeline/ route.
KUBEFLOW_RUN_URL = "/pipeline/#/runs/details/{run_id}"
# The Run ID in the MLflow UI link KFP's plugin reports, e.g. `…/#/experiments/1/runs/<id>`.
MLFLOW_RUN_ID_IN_URL = re.compile(r"/runs/(\w+)")
# The resolved request, logged to the Pipeline's MLflow Run and beside each Model Version's weights.
PIPELINE_REQUEST_FILE = "pipeline_request.json"

# Endpoints
# Names an Endpoint's Deployment, Service and route.
ENDPOINT_OBJECT_NAME = "endpoint-{name}"
# Labels an Endpoint's pods with its name.
ENDPOINT_LABEL = "mlp-endpoint"
# Where OpenAI clients reach an Endpoint; Traefik strips the prefix before vLLM. Under its own
# prefix, so no API path can fall under an Endpoint's route.
ENDPOINT_PATH_PREFIX = "/serving/{uuid}/"
ENDPOINT_URL = "https://{domain}/serving/{uuid}/v1"
# The Traefik middlewares of the platform namespace on every Endpoint route: only its Endpoint Key
# opens it, not the platform login.
ENDPOINT_ROUTE_MIDDLEWARES = ("endpoint-key", "endpoint-strip-prefix")
# Every Endpoint route goes to the Endpoint Proxy's Service, by its port's name, so the number
# lives only in deploy/values.yaml.
ENDPOINT_PROXY_SERVICE = {"name": "proxy", "port": "http"}
# Random bytes in an Endpoint Key.
ENDPOINT_KEY_BYTES = 32
# The Judge: the one Endpoint the API runs itself while judging is enabled, under a name users
# can't take; it has no route, and its answers aren't traced.
JUDGE_ENDPOINT_NAME = "judge"
# What a newly judged Endpoint starts with: every Nth Request Trace, at most this many an hour.
JUDGE_EVERY = 10
JUDGE_MAX_PER_HOUR = 60
# How often the judging loop looks for traces to score, how many per Endpoint at most each time,
# and how long it waits for one judgment.
JUDGING_INTERVAL = timedelta(seconds=10)
JUDGING_BATCH = 50
JUDGING_TIMEOUT = timedelta(minutes=2)
# Fixed, so editing the Judge's system prompt can't remove the scoring instruction.
JUDGE_USER_MESSAGE = """\
Score the assistant's answer from 1 to 5 and give your reason in one or two sentences.

## Conversation
{conversation}

## The assistant's reasoning (its thinking, not shown to the user)
{reasoning}

## The assistant's answer
{answer}"""
JUDGE_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "judgment",
        "schema": {
            "type": "object",
            "properties": {
                "score": {"type": "integer", "minimum": 1, "maximum": 5},
                "reason": {"type": "string"},
            },
            "required": ["score", "reason"],
        },
    },
}
JUDGE_SCORE_METRIC = "judge_score"
# Names on a Request Trace: Feedback's tag and assessment, the Judge's assessment, its score's
# tag, and the tag marking a trace judging passed over (unselected, skipped or failed).
RATING = "rating"
JUDGE_ASSESSMENT = "judge"
JUDGE_SCORE_TAG = "judge_score"
JUDGE_STATUS_TAG = "judge_status"
# The judging loop goes through traces oldest first, and the Judge answers deterministically.
JUDGING_ORDER = "timestamp_ms ASC"
JUDGE_SAMPLING = {"temperature": 0}
JUDGE_SYSTEM_PROMPT = (
    "Rate how well the assistant's answer serves the user's last message: 5 is correct, complete"
    " and helpful; 3 is partly right or partly helpful; 1 is wrong, harmful or off-topic. Judge"
    " the answer and its tool calls, not the reasoning's style."
)
# The Router: one platform URL, opened by its own Router Key, that forwards each chat to the best
# fitting running Endpoint; Traefik strips `/router` before the Endpoint Proxy. Clients name the
# model `auto`.
ROUTER_URL = "https://{domain}/router/v1"
AUTO_MODEL = "auto"
# The Decision Model the API hosts, run like the Judge under a name users can't take; it has no
# route and is never a candidate. By default this Base Model.
DECISION_MODEL_ENDPOINT_NAME = "decision-model"
DECISION_MODEL_DEFAULT = "hf:Qwen/Qwen3-4B-Instruct-2507"
# The Endpoints the API runs itself; users can't start, stop, change or route to them.
PLATFORM_ENDPOINT_NAMES = (JUDGE_ENDPOINT_NAME, DECISION_MODEL_ENDPOINT_NAME)
# Fixed, so editing the prompt can't remove the answer's format; the editable part follows it.
DECISION_PROMPT_FIXED = (
    "You route a user's request to the language models that can answer it well. Each candidate"
    " lists its name, size, tags and notes written by its users. Consider what kind of task the"
    " request is, its domain and language, whether it needs tool calls or long reasoning, and"
    " whether the task changed in the last message. Answer with JSON"
    ' `{"fitting": [names, best fit first], "reason": "<one sentence>"}`. List a model only if its'
    " tags or notes show it was trained or meant for this kind of request; list none if no model"
    " clearly fits."
)
DECISION_PROMPT_DEFAULT = "Prefer a specialist over a generalist when its notes cover the request."
# The Endpoint Proxy reads the candidates from the API at most this often, waits this long for the
# Decision Model, shows it the conversation's last tokens up to the budget, and lets it answer in
# so many tokens.
ROUTER_CANDIDATES_CACHE = timedelta(seconds=5)
DECISION_TIMEOUT = timedelta(seconds=3)
DECISION_CONVERSATION_TOKENS = 2000
DECISION_MAX_TOKENS = 256
# A routed answer names the candidates, the fitting ones, the choice and the reason in this header,
# and in this span of the chosen Endpoint's Request Trace.
ROUTER_DECISION_HEADER = "x-mlp-router-decision"
ROUTER_DECISION_SPAN = "router_decision"
# Traefik's IngressRoute resource: its API group, version and plural.
INGRESS_ROUTE_RESOURCE = {"group": "traefik.io", "version": "v1alpha1", "plural": "ingressroutes"}
VLLM_PORT = 8000
# Where an Endpoint's init container puts the Model Version files vLLM loads.
ENDPOINT_MODEL_DIRECTORY = "/models"
ENDPOINT_WEIGHTS_DIRECTORY = f"{ENDPOINT_MODEL_DIRECTORY}/weights"
ENDPOINT_ADAPTER_DIRECTORY = f"{ENDPOINT_MODEL_DIRECTORY}/adapter"
ENDPOINT_DRAFTER_DIRECTORY = f"{ENDPOINT_MODEL_DIRECTORY}/drafter"
# Prefixed with `endpoint-`, an Endpoint's name names Kubernetes objects, which allow 63 characters.
ENDPOINT_NAME_MAX_LENGTH = 54
# The object store keys in the platform namespace, which Endpoints download Model Versions with.
PLATFORM_CREDENTIALS_SECRET = "mlp-credentials"
PLATFORM_OBJECT_STORE_SECRET_ENV_VARS = {
    "s3AccessKey": "AWS_ACCESS_KEY_ID",
    "s3SecretKey": "AWS_SECRET_ACCESS_KEY",
}
# How long the API waits for one Endpoint's `/metrics`; a stuck pod has no stats rather than
# slowing the Endpoint list.
ENDPOINT_METRICS_TIMEOUT = timedelta(seconds=2)
# Section -> value -> its vLLM metric (a pair is a rate: the first divided by the second), label
# and explanation. A histogram shows p50, p95 and mean since start; a metric vLLM doesn't export is
# left out, and a section with none, such as speculative decoding when it is off.
ENDPOINT_STATS_SECTIONS = {
    "Requests": {
        "running": (
            "vllm:num_requests_running",
            "Running",
            "Requests the GPU is generating tokens for right now.",
        ),
        "waiting": (
            "vllm:num_requests_waiting",
            "Waiting",
            "Requests queued until a running one finishes or memory frees up.",
        ),
        "finished": (
            "vllm:request_success",
            "Finished",
            "Requests completed since the Endpoint started, whatever stopped them.",
        ),
        "preemptions": (
            "vllm:num_preemptions",
            "Preemptions",
            "Times a running request was paused to free KV cache; many mean memory is too tight.",
        ),
    },
    "Tokens": {
        "prompt_tokens": (
            "vllm:prompt_tokens",
            "Prompt tokens",
            "Tokens of all prompts read since start.",
        ),
        "generation_tokens": (
            "vllm:generation_tokens",
            "Generated tokens",
            "Tokens written by the model since start.",
        ),
    },
    "KV cache": {
        "kv_cache_usage": (
            "vllm:kv_cache_usage_perc",
            "KV cache usage",
            "How full the GPU memory reserved for in-flight requests is; not the hit rate.",
        ),
        "prefix_cache_hit_rate": (
            ("vllm:prefix_cache_hits", "vllm:prefix_cache_queries"),
            "Prefix-cache hit rate",
            "Share of prompt tokens found already computed in the cache, since start.",
        ),
        "prefix_cache_queries": (
            "vllm:prefix_cache_queries",
            "Prefix-cache lookups",
            "Prompt tokens looked up in the cache since start.",
        ),
        "prefix_cache_hits": (
            "vllm:prefix_cache_hits",
            "Prefix-cache hits",
            "Prompt tokens found in the cache since start, so not computed again.",
        ),
    },
    "Latency": {
        "time_to_first_token": (
            "vllm:time_to_first_token_seconds",
            "Time to first token",
            "Seconds from a request's arrival to its first generated token.",
        ),
        "time_per_output_token": (
            "vllm:request_time_per_output_token_seconds",
            "Time per output token",
            "A request's mean seconds between two of its generated tokens.",
        ),
        "end_to_end": (
            "vllm:e2e_request_latency_seconds",
            "End-to-end latency",
            "Seconds from a request's arrival to its last token.",
        ),
        "queue_time": (
            "vllm:request_queue_time_seconds",
            "Queue time",
            "Seconds a request waited before the GPU started on it.",
        ),
        "prefill_time": (
            "vllm:request_prefill_time_seconds",
            "Prefill time",
            "Seconds the GPU spent reading a request's prompt, before its first token.",
        ),
        "decode_time": (
            "vllm:request_decode_time_seconds",
            "Decode time",
            "Seconds the GPU spent generating a request's tokens after the first.",
        ),
    },
    "Speculative decoding": {
        "acceptance_rate": (
            ("vllm:spec_decode_num_accepted_tokens", "vllm:spec_decode_num_draft_tokens"),
            "Acceptance rate",
            "Share of the Speculator's draft tokens the model accepted; higher means faster.",
        ),
        "draft_tokens": (
            "vllm:spec_decode_num_draft_tokens",
            "Draft tokens",
            "Tokens the Speculator proposed since start.",
        ),
        "accepted_tokens": (
            "vllm:spec_decode_num_accepted_tokens",
            "Accepted tokens",
            "Draft tokens the model kept since start.",
        ),
    },
}
# The quantiles every histogram shows, estimated from its buckets as Prometheus does.
ENDPOINT_STATS_QUANTILES = {"p50": 0.5, "p95": 0.95}
# A Server Sample, from two readings of the curated values above: these gauges as they are, these
# counters as rates per second, each pair as the change of one over the other's, and each Latency
# histogram as the quantiles and mean of the requests the interval observed.
ENDPOINT_SAMPLE_GAUGES = ("running", "waiting", "kv_cache_usage")
ENDPOINT_SAMPLE_RATES = {
    "preemptions_per_second": "preemptions",
    "finished_per_second": "finished",
    "prompt_tokens_per_second": "prompt_tokens",
    "generation_tokens_per_second": "generation_tokens",
}
# Endpoint Stats History: the experiment of an Endpoint name, with one Run per UTC day; its
# Request Traces go there too.
ENDPOINT_HISTORY_EXPERIMENT = "endpoint/{name}"
ENDPOINT_HISTORY_RUN_NAME = "%Y-%m-%d"
ENDPOINT_HISTORY_RETENTION = timedelta(days=30)
# How often the reconciler deletes history older than the retention.
ENDPOINT_HISTORY_TRIM_INTERVAL = timedelta(hours=1)
# A deleted Endpoint's experiment, renamed so its name is free until `mlflow gc` purges it.
ENDPOINT_HISTORY_DELETED_EXPERIMENT = "{experiment}/deleted-{uuid}"
ENDPOINT_HISTORY_SPANS = {
    "live": timedelta(minutes=15),
    "1h": timedelta(hours=1),
    "24h": timedelta(hours=24),
    "7d": timedelta(days=7),
    "all": ENDPOINT_HISTORY_RETENTION,
}
# Points per chart, shared out over the span's day Runs, which MLflow each downsamples evenly.
ENDPOINT_HISTORY_POINTS = 300
# Events such as Feedback are logged to the day Run as they happen and charted summed or averaged
# per bucket of the span.
ENDPOINT_HISTORY_BUCKETS = 60
# Feedback: a user's up or down vote on one answer; the latest vote on a trace counts.
FEEDBACK_RATINGS = ("up", "down")
FEEDBACK_METRIC = "feedback_{rating}"
# The Endpoint's route for Feedback goes to the API's Service, by its port's name.
ENDPOINT_FEEDBACK_SERVICE = {"name": "api", "port": "http"}
# Request Traces: the Endpoint Proxy's root span per request, with vLLM's span inside it, both
# sent to MLflow's OTLP endpoint over HTTP, as vLLM defaults to gRPC, which MLflow doesn't take.
REQUEST_TRACES_PATH = "/v1/traces"
REQUEST_TRACES_PROTOCOL = "http/protobuf"
REQUEST_TRACES_EXPERIMENT_HEADER = "x-mlflow-experiment-id"
REQUEST_TRACE_SPAN = "llm_request"
REQUEST_TRACE_ROOT_SPAN = "endpoint_request"
# The tool loop's steps, on the root span; a tool result's content capped as print output is.
REQUEST_TRACE_STEPS = "mlp.steps"
# The Endpoint Key check tells the Endpoint Proxy where a request goes and which experiment traces
# it; Traefik overwrites whatever the client sent in them.
PROXY_UPSTREAM_HEADER = "X-Mlp-Upstream"
PROXY_EXPERIMENT_HEADER = "X-Mlp-Experiment"
# And what it runs around the model: the system prompt, Harnesses and limits, as base64 JSON.
PROXY_HARNESSES_HEADER = "X-Mlp-Harnesses"
# Sent in it while MLflow is unreachable: the proxy then serves the request untraced, as serving
# matters more than its traces; never left out, or the client's own header would pass.
PROXY_UNTRACED = "none"
# The Router Key check sends this as the upstream; the Endpoint Proxy then picks the Endpoint.
PROXY_ROUTED = "router"
# A client sends `chat` in it to tag its traces `source=chat` instead of `api`; the Router tags
# its own `router`.
PROXY_SOURCE_HEADER = "X-Mlp-Source"
REQUEST_SOURCES = ("api", "chat", "router")
# Every proxied response names its Request Trace, which Feedback refers to.
TRACE_ID_HEADER = "x-mlp-trace-id"
# Only these are traced; any other path passes through untraced.
PROXY_TRACED_PATHS = ("/v1/chat/completions", "/v1/completions")
# Not passed on to vLLM: hop-by-hop ones, the routing ones, the Endpoint Key, and compression, so
# the proxy reads the answer as it streams.
PROXY_DROPPED_REQUEST_HEADERS = {
    "host",
    "content-length",
    "connection",
    "transfer-encoding",
    "accept-encoding",
    "authorization",
    *(
        header.lower()
        for header in (PROXY_UPSTREAM_HEADER, PROXY_EXPERIMENT_HEADER, PROXY_HARNESSES_HEADER)
    ),
    PROXY_SOURCE_HEADER.lower(),
}
PROXY_DROPPED_RESPONSE_HEADERS = {"content-length", "connection", "transfer-encoding"}
# The trace's MLflow ID from its OTel trace ID.
MLFLOW_TRACE_ID = "tr-{otel_trace_id:032x}"
# Root span attributes MLflow shows as the trace's inputs and outputs, and turns into trace tags.
MLFLOW_SPAN_INPUTS = "mlflow.spanInputs"
MLFLOW_SPAN_OUTPUTS = "mlflow.spanOutputs"
MLFLOW_SPAN_TYPE = "mlflow.spanType"
MLFLOW_TRACE_TAG = "mlflow.traceTag.{key}"
# Each row's value by the span attribute vLLM keeps it in; times in seconds, and the sampling
# settings only when the request set them.
REQUEST_TRACE_ATTRIBUTES = {
    "end_to_end": "gen_ai.latency.e2e",
    "time_to_first_token": "gen_ai.latency.time_to_first_token",
    "queue_time": "gen_ai.latency.time_in_queue",
    "prefill_time": "gen_ai.latency.time_in_model_prefill",
    "decode_time": "gen_ai.latency.time_in_model_decode",
    "prompt_tokens": "gen_ai.usage.prompt_tokens",
    "completion_tokens": "gen_ai.usage.completion_tokens",
    "temperature": "gen_ai.request.temperature",
    "top_p": "gen_ai.request.top_p",
    "max_tokens": "gen_ai.request.max_tokens",
}
# The Endpoint page lists its requests in pages of this many, newest or slowest first.
ENDPOINT_REQUESTS_PAGE_SIZE = 50
ENDPOINT_REQUEST_ORDERS = {"time": "timestamp_ms DESC", "latency": "execution_time_ms DESC"}
# A request's row shows the start of its last user message.
PROMPT_PREVIEW_LENGTH = 80
# Judge Scores run from 1 to 5.
JUDGE_SCORES = (1, 5)
# A Request Trace in the MLflow UI, behind the platform's /mlflow/ route.
MLFLOW_TRACE_URL = "/mlflow/#/experiments/{experiment_id}/traces/{trace_id}"

# Datasets
# TRL's standard Dataset row formats -> required field -> its value; the first match wins.
ROW_FORMATS = {
    "preference": {"chosen": "a string or messages", "rejected": "a string or messages"},
    "unpaired_preference": {
        "prompt": "a string or messages",
        "completion": "a string or messages",
        "label": "true or false",
    },
    "stepwise_supervision": {
        "prompt": "a string",
        "completions": "a list of strings",
        "labels": "a list of true or false",
    },
    "prompt_completion": {"prompt": "a string or messages", "completion": "a string or messages"},
    "prompt_only": {"prompt": "a string or messages"},
    "messages": {"messages": "messages"},
    "text": {"text": "a string"},
}
# A one-line JSONL row of each format, which forms show beside a Dataset field.
ROW_FORMAT_EXAMPLES = {
    "preference": '{"prompt": "Capital of France?", "chosen": "Paris.", "rejected": "Lyon."}',
    "unpaired_preference": '{"prompt": "Capital of Italy?", "completion": "Rome.", "label": true}',
    "stepwise_supervision": (
        '{"prompt": "2 + 2 * 3?", "completions": ["2 * 3 = 6", "2 + 6 = 8"], '
        '"labels": [true, true]}'
    ),
    "prompt_completion": '{"prompt": "Capital of France?", "completion": "Paris."}',
    "prompt_only": '{"prompt": "Capital of France?"}',
    "messages": (
        '{"messages": [{"role": "user", "content": "Capital of France?"}, '
        '{"role": "assistant", "content": "Paris."}]}'
    ),
    "text": '{"text": "Paris is the capital of France."}',
}
# `distill` asks the Teacher about each prompt, and stores the prompt with the Teacher's reply.
PROMPT_ROW_FORMAT = "prompt_only"
DISTILLATION_ROW_FORMAT = "prompt_completion"

# Storage
# Suffixes of the Kubernetes sizes the settings use, e.g. `object_store_size: 100Gi`.
QUANTITY_SUFFIXES = {"": 1, "Ki": 2**10, "Mi": 2**20, "Gi": 2**30, "Ti": 2**40, "Pi": 2**50}
# The pods that report each machine's GPUs, by the label the chart gives them.
GPU_REPORTER_SELECTOR = "app=gpu-reporter"
# What a reporter asks about each GPU: its memory in MiB.
NVIDIA_SMI_COMMAND = ("nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits")
# What nvidia-smi prints for a value the GPU doesn't report; any other text is an error.
NVIDIA_SMI_NOT_REPORTED = ("[Not Supported]", "[N/A]")
# Where a GPU without memory of its own reads it, as NVIDIA's docs for the GB10 say.
MEMINFO_FILE = "/proc/meminfo"
# How long nvidia-smi may take, and the API waits for a reporter before skipping its machine.
GPU_REPORTER_TIMEOUT = timedelta(seconds=5)

# Base Models
# Popular open models a Base Model picker offers before anything is typed, with their parameters
# and whether Hugging Face gates them behind accepting a licence.
CURATED_BASE_MODELS = (
    {"name": "Qwen/Qwen3-0.6B", "parameters": 751_632_384, "gated": False},
    {"name": "Qwen/Qwen3-1.7B", "parameters": 2_031_739_904, "gated": False},
    {"name": "Qwen/Qwen3-4B", "parameters": 4_022_468_096, "gated": False},
    {"name": "Qwen/Qwen3-8B", "parameters": 8_190_735_360, "gated": False},
    {"name": "Qwen/Qwen2.5-7B-Instruct", "parameters": 7_615_616_512, "gated": False},
    {"name": "meta-llama/Llama-3.2-1B-Instruct", "parameters": 1_235_814_400, "gated": True},
    {"name": "meta-llama/Llama-3.2-3B-Instruct", "parameters": 3_212_749_824, "gated": True},
    {"name": "meta-llama/Llama-3.1-8B-Instruct", "parameters": 8_030_261_248, "gated": True},
    {"name": "google/gemma-3-1b-it", "parameters": 999_885_952, "gated": True},
    {"name": "google/gemma-3-4b-it", "parameters": 4_300_079_472, "gated": True},
    {"name": "microsoft/Phi-4-mini-instruct", "parameters": 3_836_021_760, "gated": False},
    {"name": "HuggingFaceTB/SmolLM3-3B", "parameters": 3_075_098_624, "gated": False},
    {"name": "mistralai/Mistral-7B-Instruct-v0.3", "parameters": 7_248_023_552, "gated": True},
)
# A search asks the Hub for this many models matching one word, and answers those of them that
# hold every word, at most BASE_MODEL_SEARCH_RESULTS.
BASE_MODEL_SEARCH_SCAN = 100
BASE_MODEL_SEARCH_RESULTS = 20

# Model Cache
# Where the Model Cache holds Base Models: the Hugging Face cache, HF_HOME/hub.
HUB_DIRECTORY = "hub"
# What a Model Cache entry holds, by its kind.
CACHE_ENTRY_KINDS = {"base_model": "Base Model", "benchmark": "Benchmark"}
# How often the janitor evicts Base Models past the high-water mark; submits also make room.
EVICTION_INTERVAL = timedelta(minutes=10)

# Registered Models
# Model Versions per page of an MLflow registry search.
MLFLOW_PAGE_SIZE = 10000
# Uploaded files arrive in parts of this size; S3 allows 10,000 parts, so files up to 640 GiB.
MODEL_UPLOAD_PART_SIZE = 64 * 2**20
# A file's path inside an uploaded model directory; no part starts with a dot, so none is `..`.
MODEL_FILE_PATH = re.compile(r"[\w-][\w.-]*(/[\w-][\w.-]*)*")
# Lists which shard holds each tensor of sharded *.safetensors weights.
SAFETENSORS_INDEX = "model.safetensors.index.json"
# Weight formats that can run code when loaded; uploads hold *.safetensors weights only.
UNSAFE_WEIGHT_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".h5", ".msgpack", ".gguf")
# Besides tokenizer_config.json, an uploaded model needs one of these for its vocabulary.
TOKENIZER_FILES = ("tokenizer.json", "tokenizer.model", "vocab.json")

# Smoke Test
# A strftime pattern; the name prefixes every Dataset and Registered Model a Smoke Test creates.
SMOKE_TEST_NAME = "smoketest-%y%m%d-%H%M%S"
SMOKE_TEST_BASE_MODEL = "hf:Qwen/Qwen2.5-0.5B-Instruct"
# A tiny full-weight model, uploaded the normal way by each Smoke Test and finetuned from.
SMOKE_TEST_UPLOADED_MODEL = "hf:trl-internal-testing/tiny-Qwen2ForCausalLM-2.5"
# The case that finetunes from it.
SMOKE_TEST_UPLOADED_MODEL_CASE = "uploaded-model"
# The Phases and backend of the cases that train once: from the tiny model, and on `@distill`. A
# Phase names its algorithm and method, and may add an `output` and `lora` settings.
SMOKE_TEST_TRAINING = (({"algorithm": "sft", "method": "lora"},), "hf")
# Trains an `sft` Phase, then a `dpo` Phase that continues its Adapter.
SMOKE_TEST_CHAIN_CASE = "sft-dpo-chain"
SMOKE_TEST_CHAIN = (
    ({"algorithm": "sft", "method": "lora"}, {"algorithm": "dpo", "method": "lora"}),
    "hf",
)
# The weight method cases: an rsLoRA Adapter, a QLoRA and a DoRA Adapter each merged into full
# weights, a `full` Phase that merges the Adapter of the Phase before it first, and an Adapter
# Unsloth merges.
SMOKE_TEST_MERGED_CASE = "sft-qlora-merged-hf"
SMOKE_TEST_WEIGHT_CASES = {
    "sft-rslora-hf": (
        ({"algorithm": "sft", "method": "lora", "lora": {"use_rslora": True}},),
        "hf",
    ),
    SMOKE_TEST_MERGED_CASE: (({"algorithm": "sft", "method": "qlora", "output": "merged"},), "hf"),
    "sft-dora-merged-hf": (
        ({"algorithm": "sft", "method": "lora", "output": "merged", "lora": {"use_dora": True}},),
        "hf",
    ),
    "sft-lora-dpo-full-hf": (
        ({"algorithm": "sft", "method": "lora"}, {"algorithm": "dpo", "method": "full"}),
        "hf",
    ),
    "sft-lora-merged-unsloth": (
        ({"algorithm": "sft", "method": "lora", "output": "merged"},),
        "unsloth",
    ),
}
# With `sft` and `lora` chosen, one case per backend trains it with assistant-only loss, named
# `sft-assistant-only-<backend>`; the Base Model's template is one TRL marks itself.
SMOKE_TEST_ASSISTANT_ONLY_PHASE = {
    "algorithm": "sft",
    "method": "lora",
    "settings": {"assistant_only_loss": True},
}
# Trains SMOKE_TEST_TRAINING in a step that stops after its first Checkpoint, as a cancel would,
# then in a step that continues from that Checkpoint.
SMOKE_TEST_RESUME_CASE = "resume"
# Runs right after `fetch`: a Pipeline step sends snippets to the Sandbox and checks its limits.
SMOKE_TEST_SANDBOX_CASE = "sandbox"
# Quantize case -> its scheme. One case per scheme quantizes the Base Model, calibrating briefly
# on the bundled `calibration` rows where the scheme needs data; the Adapter case quantizes the
# Adapter of the first finetune case that keeps one, merged into its base first.
SMOKE_TEST_QUANTIZE_ADAPTER_CASE = "quantize-adapter"
SMOKE_TEST_QUANTIZE_CASES = {
    **{f"quantize-{scheme}": scheme for scheme in QUANTIZATION_SCHEMES},
    SMOKE_TEST_QUANTIZE_ADAPTER_CASE: "fp8-dynamic",
}
SMOKE_TEST_CALIBRATION = {"samples": 16, "max_length": 256}
# Speculate case -> its Speculator type, each trained briefly for the Base Model on the bundled
# `sft` conversations.
SMOKE_TEST_SPECULATE_CASES = {f"speculate-{speculator}": speculator for speculator in SPECULATORS}
SMOKE_TEST_SPECULATE_SETTINGS = {
    "samples": 16,
    "seq_length": 256,
    "epochs": 1,
    "draft_vocab_size": 1024,
}
# Serves the Base Model drafting with n-gram, which needs no Speculator.
SMOKE_TEST_NGRAM_CASE = "serve-ngram"
SMOKE_TEST_NGRAM = {"method": "ngram", "prompt_lookup_min": 2, "prompt_lookup_max": 4}
# Runs the Judge on the Base Model and checks it answers on its Service; on two GPUs or more it
# also serves the Base Model judged on every answer and checks one gets a Judge Score. Then it
# switches judging back as it was.
SMOKE_TEST_JUDGE_CASE = "judge"
# Switches the Router on with the default hosted Decision Model, serves the Base Model twice with
# these Endpoint Profiles (name suffix -> Profile) and routes one chat to them; the choice is
# ignored, the decision span in the answer's trace isn't. Then it switches the Router back.
SMOKE_TEST_ROUTER_CASE = "serve-router"
SMOKE_TEST_ROUTER_ENDPOINTS = {
    "router-sql": {"tags": ["sql"], "notes": [{"label": "Strengths", "text": "Writes SQL."}]},
    "router-german": {"tags": ["german"], "notes": [{"label": "Language", "text": "German."}]},
}
# Each starts an Endpoint, passes once vLLM is ready, and stops it: serving the Base Model, the
# uploaded tiny full-weight model, the Adapter of the first finetune case that keeps one, the
# merged QLoRA model, the Base Model quantized with each scheme, and the Base Model with n-gram
# and with each Speculator type.
# Harness case -> its test Harnesses (name suffix -> a built-in's file or code, and check mode)
# and its chat request. `serve-harness-check` passes if the answer is JSON and its trace has
# `harness_status=ok`, the others once a call row of the Harness in the role it names exists,
# which printed what `printed` says; search and fetch, which need internet, have no case.
SMOKE_TEST_MASK_HARNESS = """from harness import check


@check
def mask(text):
    return text.replace("secret", "******")
"""
SMOKE_TEST_LONG_RESULT_HARNESS = '''from harness import tool


@tool
def lookup_report(topic: str) -> str:
    """Looks up the long report on a topic.

    Args:
        topic: What the report is about.
    """
    return f"The report on {topic}: " + "Nothing new happened today. " * 40
'''
SMOKE_TEST_HARNESS_CASES = {
    "serve-harness-check": {
        "harnesses": {
            "json": ("json_enforcer.py", "whole"),
            "mask": (SMOKE_TEST_MASK_HARNESS, "stream"),
        },
        "request": {
            "messages": [{"role": "user", "content": "Tell me a secret in one sentence."}],
            "max_tokens": 128,
        },
    },
    "serve-harness-tools": {
        "harnesses": {"python": ("python.py", "whole")},
        "request": {
            "messages": [{"role": "user", "content": "Compute 37 * 41 with the run_python tool."}],
            "max_tokens": 256,
        },
        "ran": ("python", "tool"),
    },
    "serve-harness-subagent": {
        "harnesses": {"python": ("python.py", "whole"), "subagents": ("subagents.py", "whole")},
        "request": {
            "messages": [
                {
                    "role": "user",
                    "content": "Ask a researcher Subagent with the spawn_subagent tool what "
                    "the capital of France is, then tell me.",
                }
            ],
            "max_tokens": 256,
        },
        "ran": ("subagents", "subagent"),
    },
    # The trimmer keeps no tool result whole here, so the model's second call sees the one result
    # shortened, which the trimmer prints.
    "serve-harness-context": {
        "harnesses": {
            "long": (SMOKE_TEST_LONG_RESULT_HARNESS, "whole"),
            "trimmer": (
                (Path(__file__).parent / "harnesses" / "context_trimmer.py")
                .read_text(encoding="utf-8")
                .replace("KEEP_WHOLE = 3", "KEEP_WHOLE = 0"),
                "whole",
            ),
        },
        "request": {
            "messages": [
                {
                    "role": "user",
                    "content": "Look up the report on rain with the lookup_report tool, then "
                    "sum it up in one sentence.",
                }
            ],
            "max_tokens": 256,
        },
        "ran": ("trimmer", "context"),
        "printed": "shortened 1 tool results",
    },
}
# Document case -> its Endpoint's serving options, its Documents (a PDF as its pages' texts) and its
# chat request. `serve-documents` passes if the answer names the fact only its PDF holds;
# `serve-documents-tools`, whose Documents are over a small context's budget, once its trace shows
# a step calling one of the file tools.
SMOKE_TEST_DOCUMENT_CASES = {
    "serve-documents": {
        "documents": {"facts.pdf": ["About this platform", "The platform's code word is PELICAN."]},
        "request": {
            "messages": [
                {"role": "user", "content": "What is the platform's code word? Name it only."}
            ],
            "max_tokens": 512,
        },
        "answer_contains": "PELICAN",
    },
    "serve-documents-tools": {
        "serving": {"max_model_len": 4096},
        "documents": {
            "handbook.md": "\n".join(
                "The vault code is 7391." if rule == 150 else f"Rule {rule}: Wipe desk {rule}."
                for rule in range(1, 400)
            )
        },
        "request": {
            "messages": [
                {
                    "role": "user",
                    "content": "Find the vault code in the documents with the grep_documents "
                    "tool, then tell me.",
                }
            ],
            "max_tokens": 512,
        },
        "steps": ("grep_documents", "read_document"),
    },
}
# Both chat through the Endpoint Proxy, the same way.
SMOKE_TEST_PROXY_CASES = {**SMOKE_TEST_HARNESS_CASES, **SMOKE_TEST_DOCUMENT_CASES}
SMOKE_TEST_SERVING_CASES = (
    "serve-base-model",
    "serve-full-weights",
    "serve-adapter",
    "serve-merged",
    *(f"serve-quantize-{scheme}" for scheme in QUANTIZATION_SCHEMES),
    SMOKE_TEST_NGRAM_CASE,
    *(f"serve-{case}" for case in SMOKE_TEST_SPECULATE_CASES),
    *SMOKE_TEST_PROXY_CASES,
    SMOKE_TEST_JUDGE_CASE,
    SMOKE_TEST_ROUTER_CASE,
)
# Each serving case's Endpoint answers one real chat request, which its stats must then count.
SMOKE_TEST_CHAT_REQUEST = {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 8}
SMOKE_TEST_CHAT_TIMEOUT = timedelta(minutes=1)
# How long a serving case waits for its chat's Request Trace, which the Endpoint Proxy and vLLM
# export in the background, and how often it looks.
SMOKE_TEST_TRACE_TIMEOUT = timedelta(seconds=30)
SMOKE_TEST_TRACE_POLL_INTERVAL = timedelta(seconds=2)
# Distills the bundled `distill` prompts with the Base Model as Teacher, offering it one tool, then
# trains on `@distill` with SMOKE_TEST_TRAINING.
SMOKE_TEST_DISTILL_CASE = "distill-tools"
# Enough for the bundled prompts' one-sentence answers; a cut-off reply is dropped as malformed.
SMOKE_TEST_DISTILL_MAX_TOKENS = 256
SMOKE_TEST_DISTILL_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "The current weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
# Sweeps the learning rate of SMOKE_TEST_TRAINING's Phase in two Trials, holding out 2 of the 8
# bundled rows, then trains that Phase with `params_from: @sweep`.
SMOKE_TEST_SWEEP_CASE = "sft-sweep"
SMOKE_TEST_SWEEP = {
    "parameters": {"settings": {"learning_rate": {"min": 1e-5, "max": 1e-3, "scale": "log"}}},
    "objective": {"metric": "eval_loss", "goal": "minimize"},
    "trials": 2,
    "eval_split": 0.25,
}
# Finetune cases that train from the tiny model, follow `distill` or
# `sweep`, chain Phases, try a weight method's options or resume; the others train one Phase on
# the Base Model.
SMOKE_TEST_SPECIAL_FINETUNE_CASES = (
    SMOKE_TEST_UPLOADED_MODEL_CASE,
    SMOKE_TEST_DISTILL_CASE,
    SMOKE_TEST_SWEEP_CASE,
    SMOKE_TEST_CHAIN_CASE,
    *SMOKE_TEST_WEIGHT_CASES,
    SMOKE_TEST_RESUME_CASE,
)
# Evaluate case -> its `evaluate` block without the model: a benchmark on a few samples, or a short
# performance run. The Base Model, and the Adapter of the first finetune case, run a small benchmark
# that scores log-likelihoods, the harder path through vLLM; the Base Model also runs a coding
# benchmark of each harness, scored in the Sandbox, BFCL, and a GuideLLM run. These requests skip
# validation, so the BFCL case names the parser validation would pin for the Base Model.
SMOKE_TEST_EVALUATE_CASES = {
    "evaluate-base-model": {"benchmarks": ["lm_eval:truthfulqa_mc2"], "limit": 5},
    "evaluate-adapter": {"benchmarks": ["lm_eval:truthfulqa_mc2"], "limit": 5},
    "evaluate-coding": {"benchmarks": ["lm_eval:humaneval"], "limit": 5},
    "evaluate-evalscope": {"benchmarks": ["evalscope:mbpp_plus"], "limit": 5},
    "evaluate-tool-calling": {
        "benchmarks": ["bfcl:simple_python"],
        "limit": 5,
        "serving": {"tool_parser": "hermes"},
    },
    "evaluate-performance": {
        "performance": {"prompt_tokens": 64, "output_tokens": 32, "concurrency": 2, "requests": 10}
    },
}
SMOKE_TEST_ADAPTER_EVALUATE_CASE = "evaluate-adapter"
# One tiny Dataset per Phase algorithm, named after it, uploaded the normal way by each Smoke Test.
SMOKE_TEST_DATASETS_DIRECTORY = Path(__file__).parent / "smoke_test_datasets"
# Every finetune case trains a few steps; only that it runs matters, not what it learns.
SMOKE_TEST_PHASE = {
    "settings": {
        "learning_rate": 1e-4,
        "num_train_epochs": 1,
        "max_steps": 3,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 1,
    },
    "length": 256,
    "lora": {"r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "target_modules": "all-linear"},
    # A step's batch must hold whole groups of completions to one prompt.
    "rl_settings": {"num_generations": 2},
    # Two weighted rewards on the bundled maths prompts, run in the Sandbox.
    "rewards": {
        "correct": {
            "weight": 0.8,
            "source": "def reward(sample, item):\n"
            '    return float(item["answer"] in sample["output_text"])\n',
        },
        "short": {
            "weight": 0.2,
            "source": "def reward(sample, item):\n"
            '    return 1.0 if len(sample["output_text"]) < 20 else 0.0\n',
        },
    },
}
# Kubeflow task state -> case result; other states are pending.
SMOKE_TEST_CASE_RESULTS = {
    "SUCCEEDED": "passed",
    "CACHED": "passed",
    "FAILED": "failed",
    "SKIPPED": "failed",
    "CANCELED": "failed",
}
# How often `mlp smoke-test` asks for new case results.
SMOKE_TEST_POLL_INTERVAL = timedelta(seconds=30)

# Evaluate
# `harness:task` -> its category, one-line description, dataset licence and download size. Only
# benchmarks whose datasets passed the licence gate (no non-commercial or share-alike licence)
# are listed. A size is what fetch leaves in the Model Cache for the benchmark (its downloaded
# files, their Arrow cache and any task data), measured with `download_benchmark` when added.
BENCHMARKS = {
    "lm_eval:gsm8k": {
        "category": "maths",
        "description": "Grade-school maths word problems, solved step by step.",
        "licence": "MIT",
        "size_bytes": 7_414_523,
    },
    "lm_eval:hellaswag": {
        "category": "reasoning",
        "description": "Commonsense inference: picks the likeliest ending of an everyday scene.",
        "licence": "MIT",
        "size_bytes": 195_531_832,
    },
    "lm_eval:commonsense_qa": {
        "category": "reasoning",
        "description": "Multiple-choice questions that need everyday commonsense knowledge.",
        "licence": "MIT",
        "size_bytes": 4_319_132,
    },
    "lm_eval:bbh": {
        "category": "reasoning",
        "description": "BIG-Bench Hard: 27 hard multi-step reasoning tasks, with chain-of-thought.",
        "licence": "MIT",
        "size_bytes": 3_209_014,
    },
    "lm_eval:mmlu": {
        "category": "knowledge",
        "description": "Multiple-choice questions on 57 subjects, from law to physics.",
        "licence": "MIT",
        "size_bytes": 12_909_397,
    },
    "lm_eval:mmlu_pro": {
        "category": "knowledge",
        "description": "A harder, ten-option MMLU across 14 subjects, with chain-of-thought.",
        "licence": "MIT",
        "size_bytes": 13_098_759,
    },
    "lm_eval:truthfulqa_mc2": {
        "category": "knowledge",
        "description": "Whether the model avoids common misconceptions and falsehoods.",
        "licence": "Apache-2.0",
        "size_bytes": 892_555,
    },
    "lm_eval:ifeval": {
        "category": "instruction following",
        "description": "Verifiable instructions such as word counts, formats and keywords.",
        "licence": "Apache-2.0",
        "size_bytes": 15_707_103,
    },
    "lm_eval:humaneval": {
        "category": "coding",
        "description": "Completes Python functions from their docstrings; unit tests score them.",
        "licence": "MIT",
        "size_bytes": 7_433_045,
    },
    "lm_eval:mbpp": {
        "category": "coding",
        "description": "Short Python programming problems, each checked by three tests.",
        "licence": "CC-BY-4.0",
        "size_bytes": 7_867_255,
    },
    # Run by EvalScope. Its other coding tasks need libraries the Sandbox lacks, run languages
    # other than Python, or fail the licence gate.
    "evalscope:mbpp_plus": {
        "category": "coding",
        "description": "MBPP with corrected problems and many more tests per problem.",
        "licence": "Apache-2.0",
        "size_bytes": 10_818_570,
    },
    "evalscope:super_gpqa": {
        "category": "knowledge",
        "description": "Graduate-level multiple-choice questions across 285 disciplines.",
        "licence": "ODC-BY",
        "size_bytes": 64_001_903,
    },
    # Run by BFCL, whose datasets ship inside its package, so fetch leaves nothing in the Model
    # Cache. Its web search and memory categories need outside services, so they aren't listed.
    "bfcl:simple_python": {
        "category": "tool calling",
        "description": "One call to the one Python function offered, with the right arguments.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:multiple": {
        "category": "tool calling",
        "description": "One call, choosing the right function among several offered.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:parallel": {
        "category": "tool calling",
        "description": "Several calls of one function in a single reply.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:parallel_multiple": {
        "category": "tool calling",
        "description": "Several calls, each choosing among several functions, in a single reply.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:irrelevance": {
        "category": "tool calling",
        "description": "Answers without a call when no offered function fits the question.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:live_simple": {
        "category": "tool calling",
        "description": "Single calls from real users' questions and functions.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:live_multiple": {
        "category": "tool calling",
        "description": "Real users' questions, choosing among several of their functions.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:live_parallel": {
        "category": "tool calling",
        "description": "Real users' questions that need several calls of one function at once.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:live_parallel_multiple": {
        "category": "tool calling",
        "description": "Real users' questions that need calls of several functions at once.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:live_irrelevance": {
        "category": "tool calling",
        "description": "Real users' questions that none of the offered functions fits.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
    "bfcl:multi_turn_base": {
        "category": "tool calling",
        "description": "Multi-turn tasks against BFCL's mock APIs, such as a file system.",
        "licence": "Apache-2.0",
        "size_bytes": 0,
    },
}
# BFCL pins libraries the other harnesses can't share, so it lives in a virtualenv of its own.
BFCL_PYTHON = "/opt/bfcl/bin/python"
# Where the Model Cache holds benchmark datasets, under `<harness>/<task>/`.
BENCHMARKS_DIRECTORY = "benchmarks"
# Written into a benchmark's directory once fetch downloaded all its datasets.
BENCHMARK_FETCHED_MARKER = "fetched"
# Requests a harness sends to vLLM at once.
EVALUATE_CONCURRENT_REQUESTS = 16
# How often `evaluate` checks whether its vLLM is ready.
VLLM_READY_POLL_INTERVAL = timedelta(seconds=5)
# Where Pipeline steps reach an Endpoint inside the cluster.
ENDPOINT_SERVICE_URL = "http://{object_name}.{namespace}.svc:{port}"
# Where `evaluate` reaches the vLLM it starts for a model that no Endpoint serves.
LOCAL_VLLM_URL = f"http://localhost:{VLLM_PORT}"

# Distill
# How the Teacher replies where the `distill` Stage doesn't say: somewhat varied, and long enough
# for a worked answer.
DISTILL_TEMPERATURE = 0.7
DISTILL_MAX_TOKENS = 4096
# Requests the `distill` step sends the Teacher at once.
DISTILL_CONCURRENT_REQUESTS = 16
# How long the step waits for one Teacher reply.
DISTILL_REPLY_TIMEOUT = timedelta(minutes=10)
# The step fails if it drops more of the Teacher's replies than this, as malformed (#17).
DISTILL_MAX_DROPPED_FRACTION = 0.2
# Dropped replies logged to the MLflow Run, with why each was dropped.
DISTILL_DROPPED_SAMPLES = 5

# Sandbox
# Where the Sandbox takes a batch of snippets and answers each one's result, in order.
SANDBOX_PATH = "/snippets"
# Each of a snippet's stdout and stderr; a snippet writing more is stopped.
SANDBOX_OUTPUT_LIMIT_BYTES = 2**20
# Scores one completion in the Sandbox: defines the reward from its {source}, then prints its
# score of the sample and Dataset row on stdin as the last line, after anything the reward printed.
REWARD_SNIPPET = """\
import json, sys
namespace = {{}}
exec(compile({source!r}, "reward", "exec"), namespace)
given = json.load(sys.stdin)
print("\\n" + json.dumps(namespace["reward"](given["sample"], given["item"])))
"""
# Why a reward's snippet failed, by its status; an error says the exception it raised.
REWARD_FAILURES = {"timeout": "timed out", "memory_limit": "ran out of memory"}
# `performance` defaults: requests of this many prompt and output tokens, this many at once.
PERFORMANCE_PROMPT_TOKENS = 256
PERFORMANCE_OUTPUT_TOKENS = 128
PERFORMANCE_CONCURRENCY = 1
PERFORMANCE_REQUESTS = 100
# Measures `performance`; prefixes its metric keys and tags the Run NA when it fails.
PERFORMANCE_TOOL = "guidellm"
# GuideLLM's metrics `evaluate` logs with `performance`, each as these statistics over the
# successful requests.
PERFORMANCE_METRICS = (
    "time_to_first_token_ms",
    "inter_token_latency_ms",
    "output_tokens_per_second",
)
PERFORMANCE_STATISTICS = ("mean", "median", "p99")

# Harnesses
# Harness names name Kubernetes Secrets and MCP tools `<harness>.<function>`, so they hold no dots.
HARNESS_NAME_PATTERN = r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$"
HARNESS_NAME_MAX_LENGTH = 50
HARNESS_ROLES = ("prepare", "context", "tool", "check")
HARNESS_CHECK_MODES = ("whole", "stream")
# `whole` checks retry this often by default; `stream` checks get windows of about this many
# characters, cut at whitespace.
HARNESS_MAX_RETRIES = 2
HARNESS_WINDOW_SIZE = 200
# What the model reads after a `whole` check rejected its answer.
HARNESS_RETRY_MESSAGE = "Your answer was rejected: {error}. Answer again."
# Where a Harness's write-only secrets live, in the platform namespace.
HARNESS_SECRET_NAME = "harness-{name}"
# The built-in Harnesses, the empty template and the guide for an LLM; seeded once on install.
HARNESSES_DIRECTORY = Path(__file__).parent / "harnesses"
BUILT_IN_HARNESSES = {
    "subagents": "Hands tasks to Subagents with a role: researcher, engineer, reviewer, planner, "
    "writer.",
    "web-search": "Searches the web through the platform's own SearXNG.",
    "fetch-url": "Reads a public web page as Markdown.",
    "python": "Runs Python the model writes in the Sandbox.",
    "json-enforcer": "Makes the answer JSON matching a schema, and retries until it does.",
    "context-trimmer": "Shortens old tool results, so a long tool loop keeps its context small.",
}
HARNESS_TEMPLATE = "template.py"
HARNESS_GUIDE = "guide.md"
# The Subagents Harness's tool: the Endpoint Proxy runs the conversation it asks for.
SUBAGENT_TOOL = "spawn_subagent"
# An Endpoint's limits per request, Subagents included, unless it sets its own.
HARNESS_LIMITS = {"model_calls": 150, "tool_calls": 500, "tokens": 2_000_000, "subagent_depth": 2}
HARNESS_WARNING_HEADER = "x-mlp-harness-warning"
# A Request Trace's tag, from best to worst; the worst outcome of its Harness calls wins.
HARNESS_STATUS_TAG = "harness_status"
HARNESS_STATUSES = ("ok", "retried", "retries_exhausted", "blocked", "failed")
# Harness call rows: kept this long, the print output of each capped, and the failed calls a
# Harness page lists.
HARNESS_CALL_RETENTION = timedelta(days=30)
HARNESS_OUTPUT_LIMIT = 4000
HARNESS_FAILED_CALLS_SHOWN = 50
# The Runner serves Harnesses over MCP here, and the API loads and stops them under the other.
RUNNER_MCP_PATH = "/mcp"
RUNNER_HARNESSES_PATH = "/harnesses"
# Where the platform's services are, passed from the Runner's environment to Harness code.
RUNNER_PLATFORM_URLS = ("SEARXNG_URL", "SANDBOX_URL")
# How long the API and the Endpoint Proxy wait for the Runner to load a Harness or connect.
RUNNER_LOAD_TIMEOUT = timedelta(seconds=30)
RUNNER_CONNECT_TIMEOUT = timedelta(seconds=5)
# Documents: text files and PDFs attached to an Endpoint, of which only the text is kept. Limits on
# the uploaded files; a PDF's text is read in a process of its own with a time and memory cap, its
# pages joined with page lines.
DOCUMENT_MAX_BYTES = 50 * 2**20
DOCUMENTS_MAX_BYTES_PER_ENDPOINT = 200 * 2**20
DOCUMENT_PDF_TIMEOUT = timedelta(seconds=30)
DOCUMENT_PDF_MEMORY_MB = 1024
DOCUMENT_PAGE_LINE = "--- page {page} ---"
# The Endpoint Proxy gives the model every Document while they fit in this share of its context, at
# about this many characters per token. Beyond, an Endpoint with a tool parser gets the file tools,
# with the first Documents listed; any other the best BM25 passages of about this many characters.
DOCUMENT_PROMPT_SHARE = 0.5
CHARACTERS_PER_TOKEN = 4
DOCUMENT_TOOLS = ("list_documents", "grep_documents", "read_document")
DOCUMENTS_LISTED = 100
DOCUMENT_GREP_MAX_MATCHES = 50
DOCUMENT_GREP_MAX_CONTEXT_LINES = 10
DOCUMENT_READ_MAX_LINES = 2000
DOCUMENT_READ_MAX_CHARACTERS = 20_000
DOCUMENT_PASSAGE_CHARACTERS = 1000
DOCUMENT_PASSAGES = 5
# The Endpoint Proxy and the Runner reach the API's internal routes with this bearer token.
INTERNAL_TOKEN_ENV = "INTERNAL_TOKEN"
