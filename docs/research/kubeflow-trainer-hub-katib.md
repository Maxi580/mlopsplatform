# Kubeflow Trainer, Kubeflow Hub and Katib

Checked on 2026-10-08 against the pins on `main` (3e4eb14): KFP 2.17.2, Optuna 5.0.0, mlflow-skinny 3.16.1, `gpu_count: 1` in every values file.

## Verdict

| Component | Verdict | What would change it |
|---|---|---|
| **Kubeflow Trainer** v2.3.0 | **Not now.** | A model that does not fit on one node, or hosts with more than one GPU node. Then a `finetune` step could hand its training to a TrainJob. |
| **Kubeflow Hub** (formerly Model Registry) v0.3.17 | **Never**, as long as MLflow stays. | Only if we dropped MLflow's Model Registry, which we have no reason to do. |
| **Katib** v0.19.0 | **Never.** | Nothing on our side. Kubeflow is building its replacement inside Trainer (`OptimizationJob`). If we ever need Trials in parallel, Optuna can share one study in our Postgres first. |

All three install cleanly on amd64 and arm64. Arch support decides nothing here. The verdicts come from what each one adds for a single-team, single-node, usually single-GPU platform. Each one is a new controller, new CRDs, a webhook and (for Hub and Katib) a new database. None of them removes a line of our code.

## Kubeflow Trainer

### Facts

- **Status.** The latest release is v2.3.0, from 2026-08-07 ([release](https://github.com/kubeflow/trainer/releases/tag/v2.3.0)). The API is still `trainer.kubeflow.org/v1alpha1` ([api](https://github.com/kubeflow/trainer/tree/v2.3.0/pkg/apis/trainer/v1alpha1)). v2.3 shipped breaking changes, and users "must first upgrade to v2.3 before upgrading to any later version" ([changelog](https://github.com/kubeflow/trainer/blob/v2.3.0/CHANGELOG/CHANGELOG-2.3.md)). The repo is very active (last push 2026-10-07).
- **What it installs.** It adds three CRDs (`TrainJob`, `TrainingRuntime`, `ClusterTrainingRuntime`), a controller with a validating webhook, and **JobSet** v0.12.0 as a Helm dependency. LeaderWorkerSet is pulled in only for the data cache ([Chart.yaml](https://github.com/kubeflow/trainer/blob/v2.3.0/charts/kubeflow-trainer/Chart.yaml)). Kueue is optional and not installed ([ROADMAP](https://github.com/kubeflow/trainer/blob/v2.3.0/ROADMAP.md)). It needs Kubernetes ≥ 1.31 ([install guide](https://github.com/kubeflow/trainer/blob/v2.3.0/docs/operator-guides/installation.md)). Our k3s v1.37 meets that.
- **ARM.** These images are amd64 + arm64 at v2.3.0, per the registry manifest indexes: `trainer-controller-manager` (also ppc64le), `torchtune-trainer`, `model-initializer`, `dataset-initializer` and `registry.k8s.io/jobset/jobset:v0.12.0`. Only `mlx-runtime` is amd64-only ([build matrix](https://github.com/kubeflow/trainer/blob/v2.3.0/.github/workflows/build-and-push-images.yaml#L62-L88)).
- **What it does.** A TrainJob runs a container on `numNodes` pods through a JobSet. The `torch` ML policy wires up `torchrun` across them ([torch_distributed.yaml](https://github.com/kubeflow/trainer/blob/v2.3.0/manifests/base/runtimes/torch_distributed.yaml)). It also ships DeepSpeed, JAX, MLX, XGBoost and Flux runtimes, and gang scheduling through Coscheduling, Volcano or Kueue.
- **LLM fine-tuning runtimes.** The only `BuiltinTrainer` is `TorchTuneConfig` ([overview](https://github.com/kubeflow/trainer/blob/v2.3.0/docs/user-guides/builtin-trainer/overview.md)). It comes with three ready runtimes: Llama 3.2 1B/3B and Qwen 2.5 1.5B ([runtimes](https://github.com/kubeflow/trainer/tree/v2.3.0/manifests/base/runtimes/torchtune)). TorchTune itself stopped adding features in July 2025 ([torchtune#2883](https://github.com/pytorch/torchtune/issues/2883)). Kubeflow's discussion of TRL, Unsloth or LLaMA-Factory as a replacement ([#2752](https://github.com/kubeflow/trainer/issues/2752)) moved to KEP-2839 "Dynamic LLM Trainer Framework", which is still open ([#2839](https://github.com/kubeflow/trainer/issues/2839)). There is **no TRL or Unsloth BuiltinTrainer**, and none covers DPO, GRPO, distillation or a Sweep.
- **KFP integration.** There is **no official KFP component** for a TrainJob. The old `components/kubeflow/*-launcher` components are gone from `kubeflow/pipelines` at 2.17.2 ([components @2.17.2](https://github.com/kubeflow/pipelines/tree/2.17.2/components)). `kubeflow/pipelines-components` has an empty `components/training` package ([repo](https://github.com/kubeflow/pipelines-components)). The tracking issue for "Trainer integration in KFP" was closed as stale on 2026-06-13 without a shipped component ([sdk#84](https://github.com/kubeflow/sdk/issues/84)). The way that works today is a KFP step that calls the Kubeflow SDK `TrainerClient`, creates the TrainJob and polls it. The pipeline-runner service account then also needs RBAC on `trainjobs` (our inference, not tested).

### For our setup

| Advantages | Disadvantages |
|---|---|
| Multi-node training (torchrun/DeepSpeed across pods) with gang scheduling. We cannot do that today: a `finetune` step is one pod on one node, and our code has no `torchrun` or `accelerate` launcher. | We run one node with `gpu_count: 1`. A TrainJob on one GPU is one pod, the same as our KFP step but with an extra hop. |
| Images ship for both archs. | Two layers per Phase: a KFP step that only waits, plus a TrainJob whose pods we must give the Model Cache, the object store, MLflow, the Sandbox URL and Secrets. Today `use_trainer` does that once on the KFP task. |
| | Its LLM path (TorchTune) does not fit us: it is feature-frozen, has a fixed model list and SFT only. Our TRL and Unsloth code stays either way. |
| | New CRDs, a webhook and JobSet, at `v1alpha1`, with a forced upgrade stop at v2.3. |
| | Logs, status and cancel would span two objects. A cancelled KFP run does not delete the TrainJob unless we add that. |

**Trigger.** Adopt it when one Phase has to span nodes. Even then, start with `CustomTrainer` running our existing `finetune` entrypoint, not a BuiltinTrainer. Multi-GPU on one node does not need it: `torchrun` or `accelerate launch` inside our existing step is the smaller change.

## Kubeflow Hub (Model Registry)

### Facts

- **Name and status.** The repo `kubeflow/model-registry` now redirects to `kubeflow/hub`. Kubeflow Hub is an umbrella for the **Model Registry** and a **Catalog**, and "was formerly known as Model Registry". It is labelled **Alpha** ([README](https://github.com/kubeflow/hub/blob/v0.3.17/README.md#L9-L19)). Red Hat drives it and promises 12 months' notice before ending maintenance (same README). Images now live under `ghcr.io/kubeflow/hub/*`. The docs still sit at [kubeflow.org/…/model-registry](https://www.kubeflow.org/docs/components/model-registry/installation/).
- **Maturity.** It releases often: v0.3.17 on 2026-09-21, about two releases a month ([releases](https://github.com/kubeflow/hub/releases)). The REST API is `v1alpha3` ([OpenAPI](https://github.com/kubeflow/hub/blob/v0.3.17/api/openapi/model-registry.yaml)). KEP-0004 plans a breaking move to `v1` and drops its experiment tracking, telling users to "migrate to MLflow, Weights & Biases, or Kubeflow Pipelines" ([KEP-0004](https://github.com/kubeflow/hub/blob/v0.3.17/proposals/KEP-0004-api-v1-graduation/README.md)).
- **What it stores.** It stores **metadata only**: Registered Model → Model Version → Model Artifact, with a `uri` that points at storage ([logical model](https://github.com/kubeflow/hub/blob/v0.3.17/docs/logical_model.md)). The files stay wherever we put them. MLflow's registry already gives us names, versions, tags and the files behind `models:/name/version` (`model_versions.py`).
- **Install.** Standalone needs neither Istio, Profiles nor the central dashboard. It is `kubectl apply -k overlays/db` (MySQL 8.3) or `overlays/postgres` (Postgres 16) ([install docs](https://www.kubeflow.org/docs/components/model-registry/installation/), [overlays](https://github.com/kubeflow/hub/tree/v0.3.17/manifests/kustomize/overlays)). The UI has a `standalone` overlay ([ui overlays](https://github.com/kubeflow/hub/tree/v0.3.17/manifests/kustomize/options/ui/overlays)).
- **KServe.** The coupling is optional: a `model-registry://` storage initializer for KServe ([options/csi](https://github.com/kubeflow/hub/tree/v0.3.17/manifests/kustomize/options/csi)). We serve with our own vLLM Endpoints, not KServe, so it buys us nothing.
- **ARM.** `server`, `ui` and `storage-initializer` at v0.3.17 are amd64 + arm64 (manifest indexes).

### For our setup

| Advantages | Disadvantages |
|---|---|
| A registry UI separate from MLflow's. | It **duplicates** MLflow's Model Registry, which we keep anyway for Runs. We would have two sources of truth for every Model Version, or a migration of `model_versions.py`, `mlp_api/models/*` and every `models:/` download to a second API. |
| Optional KServe `model-registry://` URIs. | It is metadata only, so we would still need MLflow or SeaweedFS paths for the files. |
| | Alpha, with a `v1alpha3` → `v1` break announced. |
| | Another server, UI and database (MySQL or Postgres) to run behind Traefik. |

**Trigger.** None realistic. It would only matter if we moved serving to KServe *and* dropped MLflow's registry.

## Katib vs Optuna for `sweep`

### Facts

- **Today.** `sweep/main.py` loads the model, tokenizer and Datasets once, then runs `study.optimize` sequentially in one KFP step. Each Trial is a nested MLflow Run. The samplers are `tpe`, `random` and `grid`. Pruning is not used.
- **Katib status.** The last release is v0.19.0, from 2025-10-30. No release in almost a year ([releases](https://github.com/kubeflow/katib/releases)). Commits in 2026 are a handful of validation fixes ([commits](https://github.com/kubeflow/katib/commits/master)). Its successor is being built in Trainer: KEP-3562 `OptimizationJob` aims for "No Katib DB or Trial CRD", an Optuna-only backend, TrainJob-only trials, and Random/Grid only in phase 1 ([KEP](https://github.com/kubeflow/trainer/blob/v2.3.0/proposals/2605-optimization-job-crd/README.md)). Its CRD is on Trainer `master` but **not in v2.3.0** ([crd dir](https://github.com/kubeflow/trainer/tree/master/charts/kubeflow-trainer/templates/crd)), and it still has open correctness bugs (e.g. [#4187](https://github.com/kubeflow/trainer/issues/4187), [#4169](https://github.com/kubeflow/trainer/issues/4169)).
- **Install footprint (standalone).** Three CRDs (Experiment, Suggestion, Trial), a controller, a db-manager, **MySQL 8.0.29** with a PVC, a UI, and validating, mutating and pod-mutating webhooks ([kustomization](https://github.com/kubeflow/katib/blob/v0.19.0/manifests/v1beta1/installs/katib-standalone/kustomization.yaml), [webhooks](https://github.com/kubeflow/katib/blob/v0.19.0/manifests/v1beta1/components/webhook/webhooks.yaml)). There are overlays to use Postgres or an external DB instead ([installs](https://github.com/kubeflow/katib/tree/v0.19.0/manifests/v1beta1/installs)). Metrics are collected by a sidecar that the webhook injects into trial pods in namespaces labelled `katib.kubeflow.org/metrics-collector-injection: enabled`.
- **Algorithms.** Each algorithm is its own suggestion image. `tpe` and `random` run on Hyperopt. `grid` and `multivariate-tpe` run on Optuna. There are also hyperband, bayesianoptimization (skopt), cmaes/sobol (goptuna), PBT, ENAS and DARTS. Early stopping is `medianstop` only ([katib-config](https://github.com/kubeflow/katib/blob/v0.19.0/manifests/v1beta1/installs/katib-standalone/katib-config.yaml#L27-L60)). Optuna by itself has median, Hyperband, successive-halving and other pruners in-process ([pruners](https://optuna.readthedocs.io/en/stable/reference/pruners.html)).
- **ARM.** `katib-controller`, `katib-db-manager`, `katib-ui`, `file-metrics-collector`, `suggestion-optuna`, `suggestion-hyperopt`, `earlystopping-medianstop` (v0.19.0) and `mysql:8.0.29` are all amd64 + arm64 (manifest indexes). I did not check the other suggestion images.
- **KFP integration.** None at our pin. The `katib-launcher` component existed in KFP 2.3.0 ([tree](https://github.com/kubeflow/pipelines/tree/2.3.0/components/kubeflow/katib-launcher)) and is gone at 2.17.2 ([tree](https://github.com/kubeflow/pipelines/tree/2.17.2/components)).
- **Parallelism without Katib.** Optuna runs one study across processes and machines with `RDBStorage` on PostgreSQL or MySQL ([distributed tutorial](https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/004_distributed.html)). With our Postgres, N KFP steps in a `ParallelFor` could share one study.

### For our setup

| Katib advantages | Katib disadvantages |
|---|---|
| Trials in parallel as separate pods. | With `gpu_count: 1`, Trials cannot run in parallel anyway. Every Trial needs the GPU. |
| More algorithms (Hyperband, PBT, CMA-ES) and a UI. | Every Trial is a new pod that downloads or loads the model, tokenizer and Datasets again. Today we do that once per Sweep. |
| | Each Trial pod must be wired to MLflow, the Model Cache, the object store and Secrets itself, and must also write its metric to stdout or a file for the sidecar. Today a Trial is a nested Run in one process. |
| | MySQL (or a second DB in Postgres), a controller, a UI and three webhooks, including a pod mutator. That is more moving parts than the `sweep` Stage itself. |
| | No KFP component. A KFP step would create an Experiment and poll it. |
| | Upstream is winding down in favour of Trainer's `OptimizationJob`, which is unreleased and Random/Grid-only. |
| | Our `tpe` would become Hyperopt's TPE, not Optuna's, so results would change. |

**Trigger.** Only if Sweeps become too slow *and* we have several GPUs. Even then, the smaller change is Optuna `RDBStorage` in our Postgres plus a KFP `ParallelFor` of `sweep` workers. Add `MedianPruner` first if slow Trials are the problem.
