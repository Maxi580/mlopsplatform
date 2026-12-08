<p align="center"><img src="docs/assets/logo.svg" alt="SLM Factory" width="480" /></p>

<h3 align="center">Finetune, shrink, test and serve your own small language models, on one GPU machine.</h3>

<p align="center">
  <img src="https://img.shields.io/badge/Kubernetes-k3s-326CE5?style=flat-square&logo=kubernetes&logoColor=white" alt="Kubernetes" />
  <img src="https://img.shields.io/badge/Kubeflow-Pipelines-4279F4?style=flat-square&logo=kubeflow&logoColor=white" alt="Kubeflow Pipelines" />
  <img src="https://img.shields.io/badge/MLflow-tracking-0194E2?style=flat-square&logo=mlflow&logoColor=white" alt="MLflow" />
  <img src="https://img.shields.io/badge/vLLM-serving-30A2FF?style=flat-square" alt="vLLM" />
  <img src="https://img.shields.io/badge/TRL%20%C2%B7%20PEFT-training-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="TRL and PEFT" />
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.12" />
</p>

<p align="center">
  <b>
    <a href="#install">Install</a> &nbsp;·&nbsp;
    <a href="#your-first-model">Your first model</a> &nbsp;·&nbsp;
    <a href="#cli">CLI</a> &nbsp;·&nbsp;
    <a href="#how-its-built">How it's built</a> &nbsp;·&nbsp;
    <a href="#reference">Reference</a>
  </b>
</p>

---

A small model trained on your task is often as good as a big one at that task, and runs on one GPU. SLM Factory takes an open-source model from Hugging Face, **trains** it on your data, **shrinks** it, **tests** it and **serves** it as an OpenAI-compatible API, wrapped in your own Python. Everything runs on your own Kubernetes machine and is tracked in MLflow.

**Six Stages** (distill · sweep · finetune · quantize · speculate · evaluate) · **SFT · DPO · KTO · distillation · GRPO · RLOO** · **LoRA, QLoRA or full** · **Endpoints with Harnesses, Documents and a Router**

The vocabulary (Stage, Phase, Endpoint, Harness, ...) is in [`CONTEXT.md`](CONTEXT.md).

## Install

### Requirements

Rough numbers:

| | Minimum | Better |
|---|---|---|
| **OS** | Ubuntu (amd64 or arm64) with systemd. On Windows, Ubuntu in WSL 2 with systemd turned on. No macOS. | |
| **GPU** | One NVIDIA GPU with 16 GB and driver ≥ 580. It is required: there is no CPU-only mode, and AMD is not supported. | 24 GB for models up to ~4B, 48–80 GB for 7–8B |
| **Memory** | 16 GB RAM, 4 CPU cores | 32 GB RAM, 8+ cores |
| **Disk** | ~250 GB free for `dev`, ~1 TB for `prod` | SSD |

The disk holds the container images (~40 GB), the build cache, the Model Cache (downloaded models), the object store (Datasets, Checkpoints, trained models) and Postgres. Their sizes are set in `deploy/values-dev.yaml` and `values-prod.yaml`.

On Ubuntu or WSL:

```sh
git clone https://github.com/Maxi580/mlopsplatform && cd mlopsplatform
./install.sh dev
```

It installs what the host is missing, deploys the platform, asks for the shared password and writes `ca.crt`. Import `ca.crt` into your OS trust store, then open **https://localhost/**.

On a server, set `domain` in `deploy/values-prod.yaml` and run `./install.sh prod`. Running `install.sh` again upgrades and keeps all data.

## Your first model

All in the Web UI. We finetune `Qwen2.5-0.5B-Instruct`, which trains in minutes on any GPU.

1. **New Pipeline.** Pick the Base Model: type `qwen 0.5b`.
2. **Add a Phase.** Choose **SFT** and **LoRA**. The common settings are shown; **All settings** opens every TRL setting.
3. **Pick a Dataset.** **Upload…** a JSONL file with one chat per line:
   ```jsonl
   {"messages": [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."}]}
   ```
4. **Switch on more Stages** if you like: **Quantize** to make it smaller, **Evaluate** to benchmark it (e.g. `gsm8k`).
5. **Validate, then Submit.** Validation checks every setting in about a second, before any GPU work starts.
6. **Watch it** on **Pipelines**. Its links open the logs in Kubeflow and the training curves in MLflow.
7. **Serve it.** On **Serving**, pick your model under "Our models" and start an Endpoint. Once it is `running`, its URL and key work with any OpenAI client.
8. **Chat** with it on **Chat**, and rate its answers.

Next, on the Endpoint's row in **Serving**: give it **Harnesses** (web search, Python, Subagents, your own tools), **Documents** (files its model reads on every request) or a **Profile**, so the **Router** can send it the chats it is best at.

| Tab | What you do there |
|---|---|
| **Pipelines** | Watch, cancel, resume or delete Pipelines |
| **New Pipeline** | Build and start a Pipeline with a form |
| **Storage** | Upload and download Datasets and models, see Checkpoints and disk usage |
| **Serving** | Start and stop Endpoints, see their stats and requests; Harnesses, Documents, Profile, Judge, Router |
| **Harnesses** | Write and edit Harnesses |
| **Chat** | Chat with an Endpoint or the Router |

## CLI

```sh
uv tool install ./packages/interface/cli
```

The CLI reads `~/.mlp/profile.yaml`. The **Profile** holds your standard settings once, so you don't type a long Pipeline Request every time: each run just names the Stages and Phases it wants.

```yaml
url: https://localhost/
ca_cert: /path/to/mlopsplatform/ca.crt
name: my-first-slm                     # the Pipeline's name, and its models'

finetune:
  base_model: hf:Qwen/Qwen2.5-0.5B-Instruct
  phases:                              # variants, picked with --finetune
    sft: {dataset: dataset:chat}
    dpo: {dataset: dataset:pairs}
quantize: {scheme: fp8-dynamic}
evaluate: {model: "@quantize", benchmarks: [lm_eval:gsm8k]}
```

The same first model, from the terminal:

```sh
mlp login
mlp datasets upload chat.jsonl --name chat
mlp run --finetune sft --quantize --evaluate        # --finetune sft,dpo chains Phases
mlp ls
mlp endpoints start model:my-first-slm@2 --name my-slm
mlp endpoints key my-slm
```

**Pipelines**

| Command | What it does |
|---|---|
| `mlp login` | Log in with the shared password (12 hours) |
| `mlp validate` · `mlp run [--dry-run]` | Check or run the request built from the Profile: `--finetune sft,dpo`, `--distill`, `--sweep`, `--quantize`, `--speculate`, `--evaluate`, `--name` |
| `mlp ls` | List Pipelines with Kubeflow and MLflow links |
| `mlp request ID` · `mlp rerun ID` | Print a Pipeline's resolved request · run it again |
| `mlp resume ID [--gpu-share F]` | Continue a failed or cancelled Pipeline, reusing what it finished |
| `mlp cancel ID` · `mlp delete ID` | Cancel or delete a Pipeline |
| `mlp smoke-test` | Run a tiny case of every Stage, algorithm and backend |

**Storage**

| Command | What it does |
|---|---|
| `mlp datasets` · `upload FILE --name N` · `download N@V [-o PATH]` · `delete N@V` | Dataset Versions |
| `mlp models` · `upload DIR --name N [--base REF]` · `download N@V -o DIR` · `request N@V` · `delete N@V` | Model Versions |
| `mlp cache` · `free REF` | The Model Cache of Hugging Face downloads |

**Serving**

| Command | What it does |
|---|---|
| `mlp endpoints` | List Endpoints with their status and URL |
| `mlp endpoints start MODEL --name N [-o key=value] [--harness H] [--system-prompt S]` | Start one; `-o` sets any serving option, e.g. `-o max_model_len=8192` |
| `mlp endpoints show N` · `key N` · `refresh-key N` | Its details · its Endpoint Key · a new key |
| `mlp endpoints stop N` · `restart N` · `delete N` | Stop, restart or delete it |
| `mlp endpoints harnesses N [H ...]` | Set the Harnesses it runs |
| `mlp endpoints documents N [--add FILE] [--delete D] [--download D]` | Its Documents |
| `mlp endpoints profile N [--tag T] [--note Label=text]` | Its Profile, which the Router chooses by |
| `mlp harnesses` · `show` · `create N -f FILE` · `update` · `delete` · `restore` · `guide` | Harnesses; `guide` prints how to write one |
| `mlp router on` · `off` · `show` · `key [--refresh]` | The Router |
| `mlp router decision-model --endpoint N` or `--host hf:REF` | The model that picks the Endpoint |
| `mlp router prompt FILE` | Your part of its instructions |

Every command has `--help`.

## How it's built

<p align="center"><img src="docs/assets/architecture.svg" alt="SLM Factory architecture" width="960" /></p>

On the left a model is **built**: the CLI or Web UI sends a Pipeline Request, the API validates it and compiles it into a Kubeflow pipeline, and each Stage runs in its own container, logs to MLflow and registers its output. On the right it is **used**: an Endpoint serves the model with vLLM, and the Endpoint Proxy checks the key, runs the Harnesses and traces every request.

| Component | Job |
|---|---|
| **CLI · Web UI** | Thin clients: they build requests and talk only to the API |
| **Traefik** | HTTPS and one login, also for the Kubeflow and MLflow UIs |
| **API** (FastAPI) | Validates, compiles to Kubeflow, tracks Pipelines, Datasets, Models and Endpoints |
| **Stages** | One container per Stage: TRL/PEFT or Unsloth, LLM Compressor, speculators, lm-eval, EvalScope, BFCL, GuideLLM |
| **Sandbox** | Runs untrusted Python (RL rewards, model-written code) under gVisor, without network |
| **Endpoints** | vLLM servers, one per model, alive until stopped |
| **Endpoint Proxy** | Checks keys, runs the tool loop, Documents and the Router, traces requests |
| **Runner** | Runs Harness code under gVisor, with internet, served to the Proxy over MCP |
| **Kueue** | One queue for the GPU: every job and Endpoint waits for its GPU Share |
| **Postgres · MLflow · SeaweedFS** | Records · metrics, registry and traces · weights and Datasets |

## Reference

<details>
<summary><b>Pipeline Request</b></summary>

<br>

A request has a `name`, an optional `gpu_share` and at least one Stage. Stages run in this order; `GET /schema` has every field.

| Stage | What it does | Key fields |
|---|---|---|
| `distill` | A teacher answers your prompts; the answers become a Dataset | `dataset`, `teacher`, `tools` |
| `sweep` | Optuna searches settings for one Phase | `parameters`, `objective`, `trials` |
| `finetune` | Trains in one or more Phases, each on the last one's result | `base_model` or `from`, `backend` (hf, unsloth), `phases` |
| `quantize` | Makes the weights smaller | `scheme` (fp8-dynamic, w4a16-gptq, w4a16-awq, w8a8-int8, nvfp4-gptq) |
| `speculate` | Trains a Speculator that drafts tokens, for faster answers | `speculator` (eagle3, dflash, dspark, peagle), `dataset` |
| `evaluate` | Benchmarks a model and measures its speed | `benchmarks`, `limit`, `performance` |

A **Phase** has an `algorithm`, a `dataset`, a `method` (lora, qlora, full), `settings` (any TRL setting) and `output` (adapter or merged).

| Algorithm | Learns from | Dataset rows |
|---|---|---|
| `sft` | Example answers | `messages`, `prompt_completion`, `text` |
| `dpo` | A better and a worse answer | `preference` |
| `kto` | Answers marked good or bad | `unpaired_preference` |
| `distillation` | A teacher's token probabilities (needs `teacher`) | `prompt_only` |
| `grpo` · `rloo` | Your reward functions (`rewards`), run in the Sandbox | `prompt_only` |

**References**: `hf:org/name[@rev]`, `dataset:name[@v]`, `model:name[@v]`, `endpoint:name`, and earlier outputs `@distill`, `@sweep`, `@finetune`, `@quantize`.

</details>

<details>
<summary><b>Harnesses and Documents</b></summary>

<br>

A Harness is a Python file an Endpoint runs around its model:

```python
from harness import Retry, check, tool


@tool
def word_count(text: str) -> int:
    """Counts the words in a text.

    Args:
        text: The text to count.
    """
    return len(text.split())


@check
def no_apologies(text: str):
    return Retry("don't apologise") if "sorry" in text.lower() else text
```

| Decorator | Runs | Does |
|---|---|---|
| `@prepare` | Before the model | Changes the request |
| `@context` | Before every model call in the tool loop | Changes what the model sees |
| `@tool` | When the model calls it | Gives the model a tool |
| `@check` | On the answer | Passes or edits it, makes the model `Retry`, or `Block`s it |

Built-ins: `web-search`, `fetch-url`, `python` (runs code in the Sandbox), `subagents`, `json-enforcer`, `context-trimmer`. `mlp harnesses guide` has the full contract.

**Documents** are text files or PDFs attached to an Endpoint. If they fit, they go into the system prompt; if not, the model gets file tools to search them.

</details>

<details>
<summary><b>Configuration and operating</b></summary>

<br>

`deploy/values.yaml` holds every setting; `values-dev.yaml` and `values-prod.yaml` only what differs (`domain`, `extraAddresses`, disk sizes). Change one, then run `install.sh` again.

- **GPU sharing**: every job and Endpoint takes a share of one GPU's memory and waits in Kueue until it fits. Override with `gpu_share` or `-o gpu_memory_utilization=0.4`.
- **Reset the password**: `kubectl -n mlp exec -it deploy/api -- set-password`
- **Uninstall**: `./uninstall.sh` removes the platform and its data, but keeps k3s and the driver.
- **Something broken?** `mlp smoke-test` names what fails.

</details>

## Development

```sh
uv sync --all-packages && uv run pytest && uv run ruff check
cd packages/interface/webui && npm ci && npm test
```

`./install.sh dev` rebuilds the images and redeploys. Design decisions live in the GitHub issues (spec #24, architecture #25, decisions #2–#23).
