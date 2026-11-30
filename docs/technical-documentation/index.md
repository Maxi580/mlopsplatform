# Technical Documentation: SLM Factory

SLM Factory is a platform for building small language models (SLMs). A team picks an open-source model from Hugging Face, trains it for their task, makes it smaller and faster, tests it and serves it as an API, all on their own Kubernetes GPU machine.

Users describe *what* they want in one request. The platform checks it, runs it step by step, tracks every result and serves the final model.

## Where to start

| | |
|---|---|
| **[Deployment →](deployment.md)** | Install the platform on a GPU machine with one command, and open it. |
| **[CLI →](cli.md)** | Every `mlp` command: train, manage Datasets and models, serve. |
| **[Web UI →](web-ui.md)** | Finetune a model in the browser, step by step, then chat with it. |
| **[Harnesses →](harnesses.md)** | Wrap a served model with your own Python: tools, input changes, answer checks; and give it Documents. |

## Architecture

![SLM Factory architecture](architecture.svg)

The picture has two lanes, read top to bottom: on the left a model is **built**, on the right it is **used**. All *decisions* happen in the API; all *heavy work* happens in the containers below it.

**Build a model**

1. **Submit.** The user picks the Stages they want in the CLI or the Web UI. This becomes one **Pipeline Request**.
2. **Validate.** The API checks every setting in about a second and pins every model and Dataset to an exact version. Mistakes fail now, not hours into a GPU job.
3. **Start.** The API compiles the request into a **Kubeflow pipeline** and starts it.
4. **Run and register.** Kubeflow runs each Stage in its own container. Each Stage logs to MLflow and registers its output as a new **Model Version** or **Dataset Version**.

**Use a model**

5. **Serve.** The user starts an **Endpoint**: a vLLM server with an OpenAI-compatible URL and its own key, running until stopped.
6. **Chat.** Any OpenAI client calls the Endpoint through the **Endpoint Proxy**, which checks the key, runs the Endpoint's [Harnesses](harnesses.md), gives its model its [Documents](harnesses.md#documents) and records every request.
7. **Or let the Router pick.** A client calls the one **Router** URL with model `auto`. A small **Decision Model** reads the chat and every running Endpoint's Profile (tags and notes users write), and the Endpoint Proxy sends the chat to the largest Endpoint that fits.

## Components

| Layer | Component | Job |
|---|---|---|
| Users | **CLI · Web UI** | Thin clients. Build a Pipeline Request, watch Pipelines, manage Storage and Endpoints. |
| Gate | **Traefik** | The only way in: HTTPS and one login, also for the Kubeflow and MLflow UIs. |
| Control | **API** | Validates, compiles to Kubeflow, tracks Pipelines, Datasets, Models and Endpoints. |
| Control | **Endpoint Proxy** | Sits in front of every Endpoint: key check, Harnesses, tool loop, Request Traces. Also the Router: picks the Endpoint for a chat. |
| Run | **Kubeflow Pipelines** | Runs one container per Stage on the GPU. |
| Run | **Sandbox** | The only place untrusted Python runs (RL rewards, model-written code). No internet. |
| Run | **Endpoints** | vLLM servers, one per model. The platform runs two of its own: the Judge and the Router's Decision Model. |
| Run | **Runner** | Runs users' Harness code isolated (gVisor), with internet, over MCP. |
| Store | **Postgres · MLflow · SeaweedFS** | API records · metrics, registry and traces · model and dataset files (object store). |
| Store | **Model Cache** | Hugging Face models and benchmarks, downloaded once onto the GPU node's disk so every step loads them locally. |

## Stages

Stages always run in this order; users enable only the ones they need.

| Stage | What it does |
|---|---|
| `distill` | A large Teacher model answers prompts; the answers become a training Dataset. |
| `sweep` | Searches for the best training settings. |
| `finetune` | Trains in one or more Phases (SFT, DPO, KTO, logit distillation, GRPO, RLOO), with full weights or LoRA/QLoRA. |
| `quantize` | Shrinks the weights so the model needs less memory and runs faster. |
| `speculate` | Trains a small draft model that makes answers faster (speculative decoding). |
| `evaluate` | Scores the model on standard benchmarks such as `lm_eval:gsm8k`. |

## Technology stack

| Area | Tools |
|---|---|
| Platform | Kubernetes (k3s), Kueue, Traefik, gVisor |
| Pipelines | Kubeflow Pipelines |
| Training | Hugging Face TRL, PEFT |
| Quantization | LLM Compressor |
| Evaluation | lm-eval, EvalScope |
| Serving | vLLM |
| Tracking and storage | MLflow, Postgres, SeaweedFS |
| Our code | Python (FastAPI), React Web UI |
