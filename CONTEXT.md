# MLOps Platform

An internal, Kubernetes-native platform where a team finetunes, evaluates, distills and serves open-source language models, submitting work through a CLI or Web UI.

## Language

### Execution

**Pipeline Request**:
The document describing what to do: which Stages are enabled and all their settings. Built by the CLI from a CLI Profile or produced by the Web UI form; the one schema the API accepts and validates.
_Avoid_: Workflow, job spec, config (when meaning the whole request)

**CLI Profile**:
A local file holding a user's reusable settings for every Stage, including named Phase variants. The CLI builds a Pipeline Request from it, taking only the Stages and Phases named on the command line. It is never sent to the API as is.
_Avoid_: Config (when meaning this file), Pipeline Request

**Pipeline**:
One submitted Pipeline Request as it executes; the thing users list, watch, cancel, rerun and delete.
_Avoid_: Workflow, experiment, job

**Stage**:
One enabled step inside a Pipeline: `distill`, `sweep`, `finetune`, `quantize`, `speculate` or `evaluate`, always run in that order. Serving is no Stage: Endpoints start only from the Serving tab or `mlp endpoints start`.
_Avoid_: Workflow type, step, task

**Phase**:
One training algorithm run inside the `finetune` Stage (e.g. SFT, then DPO, then GRPO). Phases run in order, each starting from the previous Phase's output, and every Phase output becomes a Model Version.
_Avoid_: Step, sub-stage

**Checkpoint**:
A snapshot taken during a Phase that the Phase can be resumed from.

**Sweep**:
The `sweep` Stage: a hyperparameter search over one Phase configuration. Its output is the best parameters found, not a model; a later Phase can train with them.

**Trial**:
One training run within a Sweep. Its weights are thrown away.

**Endpoint**:
A running, OpenAI-compatible server for one model (a Model Version or a Base Model), started by a user from the Serving tab or the CLI. It outlives its Pipeline and runs until its Owner stops it or a platform upgrade resets it. One that keeps crashing is failed until an attempt becomes ready, keeping its GPU Share and its pod while Kubernetes retries. A stopped or failed one can be restarted under the same name, URL and Endpoint Key, on a new GPU Share if entered, until it is deleted.
_Avoid_: Deployment, served model, inference service

**Endpoint Key**:
The random credential that opens one Endpoint's URL; anyone holding it can call that Endpoint and nothing else. Viewable and refreshable by platform users.
_Avoid_: API key, token

**Endpoint Stats History**:
An Endpoint's stats over time, kept in MLflow under its name for 30 days and deleted with it: its Server Samples and its Request Traces. Survives stops and restarts.
_Avoid_: Monitoring, metrics (when meaning the stored history)

**Server Sample**:
The values the API reads from an Endpoint's vLLM `/metrics` every 10 seconds while it is busy and logs to MLflow: gauges such as KV-cache usage, rates, and latency percentiles over the interval.

**Judge**:
The one platform-managed vLLM server that scores Endpoints' answers. It runs while judging is enabled in the Serving tab, started, replaced and removed by the API; it's not an Endpoint users start or stop, has no URL of its own, and its answers aren't traced. Its editable system prompt says how to rate; the instruction to score 1–5 with a reason is fixed.
_Avoid_: Evaluator, grader

**Feedback**:
A user's 👍 or 👎 on one answer, sent through the Endpoint's URL with its Endpoint Key and stored on its Request Trace; the latest vote counts. Counted per day in the Endpoint Stats History.
_Avoid_: Rating (when meaning the whole concept), review

**Judge Score**:
The Judge's 1–5 rating of one answer, with its reason, stored on its Request Trace. An Endpoint opts in to have every Nth answer scored, up to a cap per hour; the average per bucket is part of its Endpoint Stats History.
_Avoid_: Grade, eval score

**Endpoint Proxy**:
The one stateless service every Endpoint route goes through to the Endpoint's vLLM, after the Endpoint Key check; it runs the Endpoint's Harnesses around the model, with their tool loop and Subagents, gives the model the Endpoint's Documents, and records each chat and completion request in its Request Trace.
_Avoid_: Gateway, router

**Router**:
The one platform-wide entry point, opened by its own Router Key while switched on, that forwards each chat request to the best fitting running Endpoint; the request then runs through that Endpoint's Harnesses and lands in its Request Trace. It runs inside the Endpoint Proxy.
_Avoid_: Gateway, load balancer

**Router Key**:
The random credential that opens the Router's URL; viewable and refreshable by platform users, like an Endpoint Key.
_Avoid_: API key, token

**Decision Model**:
The model that judges which Endpoints fit a request, from the request and each candidate's Endpoint Profile and size: a running Endpoint, or one the API hosts like the Judge. Separate from the Judge.
_Avoid_: Classifier, router model

**Endpoint Profile**:
An Endpoint's tags and notes, written by its users at any time, saying what it is good at. The Decision Model reads it.
_Avoid_: Description, model card

**Request Trace**:
The Endpoint Proxy's record of one chat or completion request, kept in MLflow: its full content (messages, tools, sampling settings, the answer, its reasoning and tool calls, any error), its status and source, and inside it vLLM's span with when it arrived, its queue, prefill and decode times and its tokens.
_Avoid_: Log, span (when meaning the whole record)

**Harness**:
A user's Python file whose `@prepare`, `@context`, `@tool` and `@check` functions an Endpoint runs around its model, in the order the Endpoint lists them. Stored by the API, editable while Endpoints use it; the built-in ones are seeded once on install. Not the evaluation harness of a Benchmark.
_Avoid_: Guardrail, middleware, plugin, agent

**Document**:
A text file or PDF attached to one Endpoint and given to its model on every request: in its system prompt while they fit, else through file tools or the best passages. Only its text is kept. Not a Harness; the Endpoint Proxy handles Documents itself.
_Avoid_: Knowledge base, attachment, RAG source

**Runner**:
The isolated service that runs Harness code, with internet, and serves it to the Endpoint Proxy over MCP.
_Avoid_: Harness runner, executor, Sandbox (which has no internet and runs Snippets)

**Tool**:
A Harness function the model may call; the Endpoint Proxy runs it in the Runner and gives the model its result. A client's own tools go back to the client.

**Subagent**:
A fresh conversation on the same Endpoint that a model starts through the Subagents Harness, with one role; its final answer is the tool's result, and it shares the request's limits.
_Avoid_: Agent, worker

**Harness Secret**:
A stored, write-only credential handed to a Harness's code as an environment variable. Unrelated to a Pipeline's Secret.

**Smoke Test**:
A built-in Pipeline, started by a user, that runs every Stage, every Phase algorithm, every weight method and every training backend on the smallest Qwen model, to prove the platform runs without errors. Output quality is ignored. A failed Case doesn't stop the rest. Afterwards it deletes everything it created except its Kubeflow run.
_Avoid_: Health check, e2e test

**Case**:
One independent check inside a Smoke Test (e.g. `fetch` or `sft-lora-hf`), run as one Kubeflow node, or for a serving case (e.g. `serve-adapter`) as an Endpoint, that passes if it runs without errors.
_Avoid_: Check, test

**Owner**:
The user a Pipeline belongs to. Recorded on every Pipeline even while there is only one user.

**Secret**:
A credential such as the Hugging Face token or a Teacher's API key, supplied with each submission and kept only while its Pipeline runs. A Pipeline Request may name a Secret but never contains its value.
_Avoid_: Credential, key, token (when meaning the platform concept)

**Job**:
A Kubernetes object that executes part of a user's submitted work. Internal: users never see or manage Jobs directly.
_Avoid_: Task, pod (when meaning the unit of work)

**Sandbox**:
The isolated place where the platform runs user-written and model-generated Python as Snippets, each in its own fresh process that keeps no state. Nothing else executes untrusted code.
_Avoid_: Code runner, executor

**Snippet**:
One piece of Python sent to the Sandbox, run as a script with its input on stdin; its result is a status (`ok`, `error`, `timeout`, `memory_limit`) and its output. Callers send Snippets in batches.
_Avoid_: Job, task, script (when meaning what the Sandbox runs)

**Run**:
An MLflow run: the tracked record of params, metrics and artifacts. Used for nothing else.
_Avoid_: Execution, experiment (when meaning a single run)

**GPU Share**:
The share of a GPU's memory, not its compute, that a GPU workload holds while it runs; whatever fits runs, the rest waits, and nothing is evicted. An Endpoint's, the Judge's and the vLLM of a `distill` or `evaluate` step's is its `gpu_memory_utilization`; every other GPU step's and Phase's is its Pipeline's `gpu_share`. Unless the user enters it, it is roughly calculated from the model and the GPU when the work is submitted, and kept until the user enters another on a Restart or Resume. Too small, the work fails with a message saying so.
_Avoid_: Fraction, reservation

### Models and data

**Base Model**:
An open-source model pulled from a model hub, used as the starting point for finetuning or as a Teacher.
_Avoid_: Pretrained model, foundation model

**Model Cache**:
Shared storage holding downloaded Base Models and datasets, so each is fetched from the hub once rather than per Job.
_Avoid_: Model store, HF cache

**Teacher**:
The model a Student learns from: through its responses to a set of prompts (the `distill` Stage), or through its token probabilities during a `finetune` Phase. Either a model run in-cluster, or, for responses only, an external model reached through an API.

**Student**:
The model being finetuned to learn from a Teacher, on a Distillation Dataset or on the Teacher's token probabilities.

**Distillation Dataset**:
A Dataset of prompt → response pairs produced by a Teacher, used to finetune a Student. Response-level only: it contains no logits. A prompt may offer tools, in which case the response may be a tool call.
_Avoid_: Synthetic dataset, teacher data

**Dataset**:
A named set of examples that the platform stores and versions, either uploaded by a user or produced by a Pipeline. Pipeline Requests refer to Datasets by name, never by storage path.
_Avoid_: Data, corpus, file (when meaning the platform concept)

**Dataset Version**:
One immutable snapshot of a Dataset, numbered 1, 2, 3… by the platform. Every upload or Pipeline output creates a new one.

**Reference**:
How a Pipeline Request names a Base Model (`hf:org/name@revision`) or a Dataset (`dataset:name@version`). The API pins every Reference to an exact commit or version when it resolves the request.
_Avoid_: Path, URI

**Registered Model**:
A named model that a Pipeline produced. Every `finetune`, `quantize` and `speculate` output becomes a new Model Version of one. Base Models are not Registered Models.
_Avoid_: Finetuned model, checkpoint (when meaning the platform concept)

**Model Version**:
One immutable output of a Registered Model, numbered 1, 2, 3… by the platform. It holds either full weights or an Adapter.

**Adapter**:
A Model Version that holds only parameter-efficient weights (e.g. LoRA). It is usable only together with the model it was trained on: a Base Model at the exact revision, or a full-weight Model Version.
_Avoid_: LoRA (when meaning any adapter), delta

**Uploaded Model**:
A Model Version that came from a user's upload rather than from a Pipeline.

**Benchmark**:
One evaluation from the platform's catalog, named `harness:task` (e.g. `lm_eval:gsm8k`), that the `evaluate` Stage runs against a model and scores. Its datasets are kept in the Model Cache.
_Avoid_: Eval, test (when meaning the platform concept)

**Speculator**:
A small draft model trained for exactly one verifier (a Model Version or Base Model), used for speculative decoding. The `speculate` Stage registers each as a Model Version of `<pipeline>-speculator`, tagged with its verifier; an Endpoint drafts only with one trained for the model it serves.
_Avoid_: Draft model (when meaning one the platform trained)
