# CLI

[← Overview](index.md)

`mlp` is a thin client for the API: it builds requests, sends them and prints the answers. Every command has `--help`.

## Set up

Write a **CLI Profile** to `~/.mlp/profile.yaml`. It holds the platform address and your reusable settings for every Stage:

```yaml
url: https://<domain>
ca_cert: ~/ca.crt
name: qwen-sft
secrets:
  hf_token: hf_...
finetune:
  base_model: hf:Qwen/Qwen2.5-0.5B-Instruct
  phases:
    sft:                         # a named Phase; the algorithm defaults to its name
      dataset: "dataset:chat"
      method: lora
    dpo:
      dataset: "dataset:preferences"
      method: lora
```

Then log in once; the login lasts 12 hours:

```sh
mlp login
```

## Pipelines

A command builds a Pipeline Request from only the Stages and Phases it names in the Profile.

| Command | What it does |
|---|---|
| `mlp validate --finetune sft` | Checks the request without running anything and prints it resolved. |
| `mlp run --finetune sft` | Submits a Pipeline that trains the `sft` Phase. |
| `mlp run --finetune sft,dpo` | Two Phases: `dpo` continues from `sft`'s output. |
| `mlp run --distill --finetune sft` | First a Teacher writes the training data, then `sft` trains on it. |
| `mlp run --sweep --finetune sft` | First searches the best settings, then trains with them. |
| `mlp run --finetune sft --quantize --evaluate` | Then shrinks the model and benchmarks it. |
| `mlp run --finetune sft --speculate` | Then trains a draft model for faster answers. |
| `mlp run ... --dry-run` | Shows what would be downloaded, without submitting. |
| `mlp ls` | Every Pipeline: status, Stages, links, why it failed. |
| `mlp cancel 7` | Stops Pipeline 7. |
| `mlp request 7` | Prints the exact request Pipeline 7 ran with. |
| `mlp rerun 7` | Runs the same request again as a new Pipeline. |
| `mlp resume 7` | Continues failed Pipeline 7, skipping what already finished. |
| `mlp delete 7` | Removes a finished Pipeline; its models stay. |

## Datasets

A Dataset is one JSONL file, versioned on every upload (`chat@1`, `chat@2`, …).

| Command | What it does |
|---|---|
| `mlp datasets` | Every Dataset Version with size and row format. |
| `mlp datasets upload chat.jsonl --name chat` | Adds the next version of `chat`. |
| `mlp datasets download chat@2` | Downloads one version. |
| `mlp datasets delete chat@1` | Deletes one version. |

## Models

| Command | What it does |
|---|---|
| `mlp models` | Every Model Version with size and where it came from. |
| `mlp models upload ./my-model --name my-model` | Uploads full weights as the next version. |
| `mlp models upload ./my-lora --name my-lora --base hf:org/name` | Uploads a LoRA Adapter for a base model. |
| `mlp models download my-model@1 -o ./my-model` | Downloads a Model Version. |
| `mlp models request my-model@1` | The request of the Pipeline that made it. |
| `mlp models delete my-model@1` | Deletes a Model Version. |
| `mlp cache` | Downloaded Hugging Face models and benchmarks, with size and last use. |
| `mlp cache free <ref>` | Frees one of them from the Model Cache. |

## Endpoints

| Command | What it does |
|---|---|
| `mlp endpoints` | Every Endpoint with model, status and URL. |
| `mlp endpoints show chat` | Its model, URL, Profile, size, tool calling and length. |
| `mlp endpoints start model:qwen-sft@1 --name chat` | Serves a Model Version (or `hf:...` for a Base Model). |
| `mlp endpoints start ... -o max_model_len=8192` | The same with vLLM options. |
| `mlp endpoints key chat` | Prints its Endpoint Key. |
| `mlp endpoints refresh-key chat` | A new key; the old one stops working. |
| `mlp endpoints stop chat` | Stops it. |
| `mlp endpoints restart chat` | Starts it again, same URL and key. |
| `mlp endpoints delete chat` | Removes a stopped Endpoint. |
| `mlp endpoints harnesses chat python json-enforcer` | Changes its [Harnesses](harnesses.md) while it runs. |
| `mlp endpoints documents chat` | Lists its [Documents](harnesses.md#documents). |
| `mlp endpoints documents chat --add handbook.pdf --delete old.md` | Uploads and deletes Documents; `--download faq.md` saves one's text. |
| `mlp endpoints profile chat --tag sql --note "Strengths=Revenue SQL"` | Adds tags and notes the Router chooses by; `--remove-tag`, `--remove-note <label>`. |

Call an Endpoint with any OpenAI client:

```python
from openai import OpenAI

client = OpenAI(base_url="https://<domain>/serving/<id>/v1", api_key="<Endpoint Key>")
client.chat.completions.create(model="chat", messages=[{"role": "user", "content": "Hi"}])
```

## Router

One URL for all Endpoints: it sends each chat to the running Endpoint that fits it best.

| Command | What it does |
|---|---|
| `mlp router on` · `mlp router off` | Switches it on or off. |
| `mlp router show` | Its settings, URL and Decision Model. |
| `mlp router key [--refresh]` | Prints its Router Key, or a new one. |
| `mlp router decision-model --endpoint chat` | Uses a running Endpoint to choose. |
| `mlp router decision-model --host hf:Qwen/Qwen3-4B-Instruct-2507 [--gpu-share 0.2]` | Lets the platform host the model that chooses. |
| `mlp router prompt prompt.txt` | Your part of its instructions. |

```python
client = OpenAI(base_url="https://<domain>/router/v1", api_key="<Router Key>")
answer = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Hi"}])
answer.model  # the Endpoint that answered
```

Add `extra_body={"allowed_endpoints": ["sql", "chat"]}` to choose only among those.

## Harnesses

| Command | What it does |
|---|---|
| `mlp harnesses` | Every Harness, its tools and the Endpoints using it. |
| `mlp harnesses show weather` | Its settings and code. |
| `mlp harnesses create weather --file weather.py` | Saves a new Harness. |
| `mlp harnesses update weather --file weather.py` | Changes it; live from the next request. |
| `mlp harnesses delete weather` | Deletes it, unless an Endpoint uses it. |
| `mlp harnesses restore json-enforcer` | Resets a built-in Harness. |
| `mlp harnesses guide > guide.md` | The guide to hand an LLM that writes a Harness. |

See [Harnesses](harnesses.md) for how to write one.

## Smoke Test

| Command | What it does |
|---|---|
| `mlp smoke-test` | Runs every Stage and algorithm on a tiny model to prove the platform works. |
