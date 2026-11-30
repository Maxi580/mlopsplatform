# Web UI

[← Overview](index.md)

The Web UI does everything the [CLI](cli.md) does, in the browser. Open `https://<domain>/` and log in with the shared password. The login also opens the Kubeflow and MLflow UIs.

| Tab | What you do there |
|---|---|
| **Pipelines** | Watch every Pipeline live, cancel or resume it, open its Kubeflow run and MLflow Run. |
| **New Pipeline** | Build and start a Pipeline with a form. |
| **Storage** | Upload and download Datasets and models, see disk usage. |
| **Serving** | Start, stop and restart Endpoints; see their live stats; give one its Harnesses, [Documents](harnesses.md#documents) and Profile; switch on the Router. |
| **Harnesses** | Write and edit [Harnesses](harnesses.md). |
| **Chat** | Chat with any running Endpoint, or the Router, and rate its answers. |

## Finetune a model, step by step

**1. Open New Pipeline.** The form builds the same Pipeline Request as `mlp run`. It shows only the fields that matter for your choices, and every field has an ⓘ that explains it.

**2. Pick the Base Model.** Type a few words (e.g. `qwen 0.5b`): the picker lists our own models, a curated list of open-source models, and every model on Hugging Face. Gated models show a 🔒 and need your Hugging Face token in the form.

**3. Add a Phase.** Pick the algorithm, e.g. **SFT**, and the method: **LoRA** (small and fast), **QLoRA** (even less memory) or **full** weights. The common settings (learning rate, epochs, LoRA rank) are shown directly; **All settings** opens every other TRL setting. Each Phase can use **Add phase** to continue, e.g. SFT then DPO. Each Phase says what it starts from.

**4. Pick the Dataset.** The picker lists only Datasets in a format the algorithm can read. **Upload…** adds a JSONL file right there; the ⓘ "Row formats" shows an example line.

**5. Switch on more Stages (optional).** For example **Evaluate** to benchmark the new model, or **Quantize** to make it smaller. Their model field is preset to "Output of Finetune".

**6. Validate, then Submit.** **Validate** shows the final request and how much will be downloaded. Errors appear next to their field. **Submit** starts the Pipeline.

**7. Watch it.** The **Pipelines** tab shows its status live, and why it failed if it did. Its links open the step graph and logs in Kubeflow, and the training curves in MLflow.

**8. Find the model.** Each finished Phase becomes a new Model Version in **Storage**, where you can download it.

**9. Serve and chat.** In **Serving**, pick the model under "Our models" and start an Endpoint. Once it is `running`, its URL and key work with any OpenAI client, and you can talk to it in the **Chat** tab.

**10. Let the Router pick.** Open an Endpoint's **Profile** in its row and say what it is good at with tags and notes. Then switch on the **Router** below the Judge: it gets one URL and key, and sends each chat to the Endpoint that fits it best. In **Chat**, pick "Router"; every answer says which Endpoint gave it.
