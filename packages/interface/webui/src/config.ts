// The KFP and MLflow UIs, behind the platform's login at the same address.
export const KUBEFLOW_UI_URL = "/pipeline/";
export const MLFLOW_UI_URL = "/mlflow/";
export const PIPELINE_LIST_REFRESH_MS = 5000;
export const ENDPOINT_LIST_REFRESH_MS = 5000;
// Where the New Pipeline form keeps its draft across reloads; Secrets are never stored.
export const DRAFT_KEY = "mlp:new-pipeline";
export const FINISHED_STATUSES = ["succeeded", "failed", "cancelled"];
export const RESUMABLE_STATUSES = ["failed", "cancelled"];
// The Stages that hold a Pipeline's `gpu_share`.
export const TRAINING_STAGES = ["sweep", "finetune", "quantize", "speculate"];
// Fields explained below them, not in an infobox; `vllm_gpu_memory_utilization` reserves nothing.
export const GPU_SHARE_FIELDS = ["gpu_memory_utilization", "gpu_share"];
// The last part of the name under which a section's further TRL/PEFT settings are kept.
export const MORE_SETTINGS = "*";
// Secret slot -> its label; the values travel beside the Pipeline Request, never inside it.
export const SECRET_SLOTS = {
  hf_token: "Hugging Face token",
  teacher_api_key: "Teacher API key",
};
// Hints for text fields whose schema pattern starts with a Reference prefix.
export const REFERENCE_PLACEHOLDERS: Record<string, string> = {
  "^hf:": "hf:org/name or hf:org/name@revision",
  "^dataset:": "dataset:name or dataset:name@version",
  "^model:": "model:name or model:name@version",
};
// Object store bucket -> what it holds, shown beside its usage.
export const BUCKET_CONTENTS: Record<string, string> = {
  platform: "Datasets and Checkpoints",
  mlflow: "Model Versions and Run artifacts",
  mlpipeline: "Kubeflow run outputs and logs",
};
// What a Model Cache entry holds, by its kind.
export const CACHE_ENTRY_KINDS = { base_model: "Base Model", benchmark: "Benchmark" };
// Object store usage, in percent, from which the meter shows a warning.
export const STORAGE_WARNING_PERCENT = 90;
// How long a form waits after a change before asking the API what it would do.
export const PREVIEW_DELAY_MS = 400;
// How far either side of a setting's default a Sweep parameter's range starts, e.g. 50%.
export const TUNED_RANGE_SPREAD = 0.5;
// The form's value under an optional section's name, e.g. the `speculate` Stage, once switched on.
export const SWITCHED_ON = "on";
// An Endpoint's stats page reloads its live values and Live charts this often, and the charts of
// the longer spans less often.
export const ENDPOINT_STATS_REFRESH_MS = 5000;
export const ENDPOINT_HISTORY_REFRESH_MS = 60 * 1000;
// The spans its charts show, by the API's name for them; ALL is everything the API keeps.
export const ENDPOINT_HISTORY_SPANS = {
  live: "Live",
  "1h": "1h",
  "24h": "24h",
  "7d": "7d",
  all: "ALL",
};
export const ENDPOINT_HISTORY_RETENTION_DAYS = 30;
// What the requests list's filters offer.
export const REQUEST_SOURCES = ["api", "chat", "router"];
export const REQUEST_STATUSES = ["ok", "error"];
export const JUDGE_SCORES = [1, 5];
export const FEEDBACK_FILTERS = ["up", "down", "none"];
// KV cache usage, in percent, from which its bar turns amber and then red.
export const KV_CACHE_WARNING_PERCENT = 70;
export const KV_CACHE_DANGER_PERCENT = 90;
// What the Serving page's n-gram drafts with: the next tokens found after the last 2 to 4 in the
// context.
export const NGRAM_LOOKUP = { prompt_lookup_min: 2, prompt_lookup_max: 4 };
// Curated stats that are shares of a whole, shown in percent.
export const PERCENT_STATS = ["kv_cache_usage", "prefix_cache_hit_rate", "acceptance_rate"];
// The stats page's charts, and room for their y-axis labels such as "123 ms".
export const CHART_HEIGHT_PX = 180;
export const CHART_Y_AXIS_WIDTH_PX = 64;
// A new reward's source: what `reward` receives and returns.
export const REWARD_TEMPLATE = `def reward(sample, item):
    # sample["output_text"] is the model's reply, sample["output_tools"] its tool calls;
    # item is the Dataset row. Return a float, higher is better, or None to skip it.
    # e.g. return float(item["answer"] in sample["output_text"])
    return 0.0
`;
// How long a model picker waits after a keystroke before it searches the Hub.
export const MODEL_SEARCH_DELAY_MS = 300;
// The References that make a field a model picker; any other field taking `dataset:` is a Dataset's.
export const MODEL_REFERENCES = ["hf:", "model:", "endpoint:"];
// What the Chat tab starts with, and the source its requests are traced with.
export const CHAT_DEFAULTS = { system: "", temperature: "0.7", max_tokens: "1024" };
export const CHAT_SOURCE = "chat";
// The Endpoint Proxy's headers: the source a client tags its traces with, and the answer's trace.
export const SOURCE_HEADER = "x-mlp-source";
// A routed answer names the candidates, the chosen Endpoint and why in it.
export const ROUTER_DECISION_HEADER = "x-mlp-router-decision";
// What a chat names as its model to have the Router choose the Endpoint.
export const AUTO_MODEL = "auto";
export const TRACE_ID_HEADER = "x-mlp-trace-id";
// Harnesses: how their checks see the answer, their roles' badges, an Endpoint's limits with
// what each counts, the warning header a skipped Harness adds, and the trace tag's values.
export const HARNESS_CHECK_MODES = {
  whole: "whole: the whole answer at once; it can retry",
  stream: "stream: windows of the answer as it streams; no retries",
};
export const HARNESS_ROLES = {
  prepare: "prepare",
  context: "context",
  tool: "tools",
  check: "check",
};
export const HARNESS_LIMITS = {
  model_calls: "Model calls",
  tool_calls: "Tool calls",
  tokens: "Tokens",
  subagent_depth: "Subagent depth",
};
export const HARNESS_LIMIT_DEFAULTS = {
  model_calls: 150,
  tool_calls: 500,
  tokens: 2000000,
  subagent_depth: 2,
};
export const HARNESS_WARNING_HEADER = "x-mlp-harness-warning";
export const HARNESS_STATUSES = ["ok", "retried", "retries_exhausted", "blocked", "failed"];
export const HARNESS_LIST_REFRESH_MS = 10000;
