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
A name under which one model (a Model Version or a Base Model) answers OpenAI-compatible requests, with its own URL, Endpoint Key, Context Files and Scripts. Started by a user from the Serving tab or the CLI, it runs until its Owner stops it, is `paused` while Pipelines use the GPU, and can be restarted under the same name, URL and key until it is deleted. Not the server behind it: that is a Model Server.
_Avoid_: Deployment, served model, inference service

**Model Server**:
One vLLM process the platform starts for Endpoints. Endpoints on the same Base Model with the same server options share one, each finetune as an Adapter on it. Its memory is calculated before it starts from the weights, the longest context and the chats at once; what doesn't fit isn't started.
_Avoid_: Endpoint, inference server

**Endpoint Key**:
The random credential that opens one Endpoint's URL; anyone holding it can call that Endpoint and nothing else. Viewable and refreshable by platform users.
_Avoid_: API key, token

**Endpoint Stats History**:
An Endpoint's stats over time, kept in MLflow under its name for 30 days and deleted with it: its Server Samples and its Request Traces. Survives stops and restarts.
_Avoid_: Monitoring, metrics (when meaning the stored history)

**Server Sample**:
The values the API reads from a Model Server's vLLM `/metrics` every 10 seconds while it is busy and logs to MLflow: running and waiting requests, KV-cache use, tokens per second and latency percentiles over the interval.

**Judge**:
The optional scoring of Endpoints' answers by the Helper Model, switched on in the Serving tab. Its editable system prompt says how to rate; the instruction to score 1–5 with a reason is fixed.
_Avoid_: Evaluator, grader

**Helper Model**:
The one model the platform itself runs for the Router and the Judge, chosen by a user and running while either is switched to use it. It takes GPU memory and pauses for training like any other Model Server, but is no Endpoint and has no URL.
_Avoid_: Decision Model, router model, judge model

**Feedback**:
A user's 👍 or 👎 on one answer, sent through the Endpoint's URL with its Endpoint Key and stored on its Request Trace; the latest vote counts. Counted per day in the Endpoint Stats History.
_Avoid_: Rating (when meaning the whole concept), review

**Judge Score**:
The Judge's 1–5 rating of one answer, with its reason, stored on its Request Trace. An Endpoint opts in to have every Nth answer scored, up to a cap per hour; the average per bucket is part of its Endpoint Stats History.
_Avoid_: Grade, eval score

**Endpoint Proxy**:
The one stateless service every Endpoint request goes through: it checks the Endpoint Key, runs the Endpoint's Scripts, adds its Context Files, runs the tool loop, and records each request in its Request Trace. The Router is part of it.
_Avoid_: Gateway, router

**Router**:
The one platform-wide entry point, opened by its own Router Key while switched on, that forwards each chat to the best fitting running Endpoint, chosen by the Helper Model or, without one, by similarity to the Endpoint Profiles. The request then runs through that Endpoint's Context Files and Scripts.
_Avoid_: Gateway, load balancer

**Router Key**:
The random credential that opens the Router's URL; viewable and refreshable by platform users, like an Endpoint Key.
_Avoid_: API key, token

**Endpoint Profile**:
An Endpoint's tags and notes, written by its users at any time, saying what it is good at. The Router chooses by it.
_Avoid_: Description, model card

**Request Trace**:
The Endpoint Proxy's record of one chat or completion request, kept in MLflow for 30 days: its full content, its status, and one step for each routing choice, filter, retrieval, model call and tool call, with vLLM's queue, prefill and decode times inside the model call.
_Avoid_: Log, span (when meaning the whole record)

**Script**:
A user's Python file with `@input_filter`, `@output_filter` and `@tool` functions, kept by name in one shared library. An Endpoint picks any number and runs them around its model in its order. Runs in the Sandbox, without internet. An input filter changes or blocks the request; an output filter passes, changes or blocks the answer, or makes the model retry. If a filter fails, the request fails.
_Avoid_: Harness (only the evaluation harness of a Benchmark), guardrail, middleware, plugin

**Context File**:
A text file or PDF attached to one Endpoint. While all of them are small they go into the prompt in whole, otherwise the best passages do; besides, the model can list, search and read them with tools.
_Avoid_: Document, knowledge base, attachment, RAG source

**Tool**:
A Script function the model may call; the Endpoint Proxy runs it in the Sandbox and gives the model its result. A client's own tools go back to the client.

**Smoke Test**:
The script a user runs to see whether the installed platform works: it uses the API like any user, runs a tiny case of every feature, goes on after a failure, and deletes what it made. Output quality is ignored.
_Avoid_: Health check, e2e test

**Case**:
One independent check inside the Smoke Test (e.g. `sft-lora-hf` or `serve-adapter`) that passes if it runs without errors.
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
The isolated place where all untrusted Python runs, under gVisor and without internet: Scripts in processes that stay warm, and Snippets each in its own fresh process that keeps no state. Nothing else executes untrusted code.
_Avoid_: Code runner, executor, Runner

**Snippet**:
One piece of Python sent to the Sandbox, run as a script with its input on stdin; its result is a status (`ok`, `error`, `timeout`, `memory_limit`) and its output. Callers send Snippets in batches.
_Avoid_: Job, task, script (when meaning what the Sandbox runs)

**Run**:
An MLflow run: the tracked record of params, metrics and artifacts. Used for nothing else.
_Avoid_: Execution, experiment (when meaning a single run)

**GPU Queue**:
The API's line of Pipelines that need the GPU. One runs at a time, in order of arrival, with the whole GPU. The first pauses every Model Server; they come back one after another once no Pipeline waits.
_Avoid_: Kueue, scheduler, lane

### Models and data

**Base Model**:
An open-source model pulled from a model hub, used as the starting point for finetuning or as a Teacher.
_Avoid_: Pretrained model, foundation model

**Model Cache**:
The part of the object store that holds downloaded Base Models and Benchmark data, so each is fetched from the hub once. Entries expire 30 days after their download and are fetched again when needed; a Pipeline or Endpoint started with one older than 20 days renews it.
_Avoid_: Model store, HF cache

**Teacher**:
The model a Student learns from: through its responses to a set of prompts (the `distill` Stage), or through its token probabilities during a `finetune` Phase. Either a Base Model or Model Version the step runs itself, or, for responses only, an external model reached through an API; never a running Endpoint.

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
