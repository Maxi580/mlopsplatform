# ARM (aarch64) support

Checked on 2026-10-07 against the pins on `main` (c03c42d). Research for issue #81.

## Verdict

ARM support is a **medium-sized job: about 6–9 working days** to reach a first full green `./install.sh dev` on the GB10 VM. Most of that time goes to the try-run, the Unsloth re-test and the KFP metadata problem. Almost the whole stack already ships arm64 builds at our pins, and our own code has almost no Intel/AMD assumptions.

There are three real problems:

1. **Four hardcoded `amd64` downloads** (nerdctl, BuildKit, helm, yq). They are trivial to fix, and they explain the QEMU crash (Q2).
2. **The `unsloth` extra cannot install on ARM at today's lock.** It resolves to torch 2.8.0 + triton 3.4.0. On PyPI that torch is a CPU-only build for aarch64, and that triton has no aarch64 wheel at all. Relocking with **Unsloth 2026.10.1** moves the extra to vLLM 0.30.0 / torch 2.13.0 / triton 3.7.1, which all ship aarch64 CUDA 13 wheels. This is the same stack the hf image already uses.
3. **Kubeflow Pipelines 2.17.2 depends on two amd64-only images.** The first is `kfp-metadata-writer`. It handles v1 pipelines only, so we can delete it. The second is the ML Metadata gRPC server `gcr.io/tfx-oss-public/ml_metadata_store_server`, which has no arm64 build at any tag. **This is the only true blocker.** We can run that one small pod under QEMU, build it ourselves, or wait for the KFP release that drops ML Metadata (already merged on KFP master).

GB10 (sm_121, CUDA 13, unified memory) is well covered at our pins. torch 2.13, vLLM 0.30 (wheel and image), triton 3.7.1, bitsandbytes 0.50.2 and FlashInfer 0.6.18 all support it. vLLM 0.30 already handles unified memory. Our `gpu_memory_utilization` defaults (0.9 for Endpoints) are too greedy for a 128 GB box that also runs k3s and the platform, though.

## Q3: Upstream images

The arch lists come from each registry's manifest index (Docker Hub, GHCR, quay, gcr.io and nvcr.io registry HTTP API, `GET /v2/<repo>/manifests/<tag>`). The full KFP list comes from `kubectl kustomize` on `env/platform-agnostic` + `cluster-scoped-resources` at tag 2.17.2.

| Image (our pin) | Pulled by | arm64 at pin? | Verdict |
|---|---|---|---|
| `python:3.12-slim` | values.yaml | yes (+386, arm, ppc64le, riscv64, s390x) | works at our pin ([hub](https://hub.docker.com/_/python/tags?name=3.12-slim)) |
| `ghcr.io/astral-sh/uv:0.12.22` | values.yaml | yes | works at our pin ([ghcr](https://github.com/astral-sh/uv/pkgs/container/uv)) |
| `node:22-alpine` | values.yaml | yes | works at our pin ([hub](https://hub.docker.com/_/node/tags?name=22-alpine)) |
| `nginxinc/nginx-unprivileged:1.29-alpine` | values.yaml | yes | works at our pin ([hub](https://hub.docker.com/r/nginxinc/nginx-unprivileged/tags?name=1.29-alpine)) |
| `postgres:17` | chart | yes | works at our pin ([hub](https://hub.docker.com/_/postgres/tags?name=17)) |
| `vllm/vllm-openai:v0.30.0` | values.yaml, stages base | **yes** (amd64, arm64) | works at our pin ([hub](https://hub.docker.com/r/vllm/vllm-openai/tags?name=v0.30.0)). arm64 variant: `NVARCH=sbsa`, `CUDA_VERSION=13.0.2`, `TORCH_CUDA_ARCH_LIST=8.0 8.7 8.9 9.0 10.0 11.0 12.0` (image config) |
| `ghcr.io/kubeflow/kfp-{api-server, frontend, persistence-agent, scheduled-workflow-controller, viewer-crd-controller, visualization-server, cache-server, cache-deployer, metadata-envoy, driver, launcher}:2.17.2` | KFP | yes | works at our pin |
| `ghcr.io/kubeflow/kfp-metadata-writer:2.17.2` | KFP | **no**, amd64 only | KFP builds it for amd64 only on purpose ([release workflow `exclude`](https://github.com/kubeflow/pipelines/blob/2.17.2/.github/workflows/image-builds-release.yml#L89-L91)). It skips KFP v2 pods ([source](https://github.com/kubeflow/pipelines/blob/2.17.2/backend/metadata_writer/src/metadata_writer.py#L198-L199)) and our compiler uses the v2 SDK (`kfp` 2.17.0), so **we can delete the Deployment** |
| `gcr.io/tfx-oss-public/ml_metadata_store_server:1.14.0` | KFP (`metadata-grpc-deployment`) | **no**: single-arch amd64 manifest, also at 1.15.0, 1.16.0, 1.17.1 and 1.21.0 | **no build.** Its [Dockerfile](https://github.com/google/ml-metadata/blob/master/ml_metadata/tools/docker_server/Dockerfile) hardcodes the x86_64 Bazel installer. The [arm64 request](https://github.com/google/ml-metadata/issues/190) has been open since 2023 with no replies. KFP removed ML Metadata on master ([#13986](https://github.com/kubeflow/pipelines/pull/13986), merged 2026-09-14), but "`release-2.18` still needs it" ([#14714](https://github.com/kubeflow/pipelines/issues/14714)). Alternatives are in Q6 |
| `quay.io/argoproj/workflow-controller:v4.0.5`, `argoexec:v4.0.5` | KFP | yes | works at our pin |
| `ghcr.io/chrislusf/seaweedfs:4.34` | KFP | yes | works at our pin |
| `mysql:8.4`, `docker.io/alpine:3.23`, `ghcr.io/containerd/busybox` | KFP | yes | works at our pin |
| `burakince/mlflow:3.16.0`, `busybox:1.38.0` | MLflow chart 1.11.7 ([values.yaml in the chart tgz](https://github.com/community-charts/helm-charts/releases/download/mlflow-1.11.7/mlflow-1.11.7.tgz)) | yes | works at our pin |
| `quay.io/jetstack/cert-manager-{controller, webhook, cainjector, startupapicheck}:v1.21.2` | cert-manager | yes | works at our pin |
| `nvcr.io/nvidia/k8s-device-plugin:v0.20.1` | [device plugin manifest](https://github.com/NVIDIA/k8s-device-plugin/blob/v0.20.1/deployments/static/nvidia-device-plugin.yml#L41) | yes | works at our pin |
| k3s v1.37.1+k3s1 bundled images: `mirrored-library-traefik:3.7.13`, coredns, local-path-provisioner, metrics-server, klipper-helm, klipper-lb, pause, busybox | k3s ([k3s-images.txt](https://github.com/k3s-io/k3s/releases/download/v1.37.1%2Bk3s1/k3s-images.txt)) | yes | works at our pin. The release also ships `k3s-arm64` and `k3s-airgap-images-arm64` ([release](https://github.com/k3s-io/k3s/releases/tag/v1.37.1%2Bk3s1)) |

The host tools all have arm64 builds at our pins:

- nerdctl 2.4.0 ([release](https://github.com/containerd/nerdctl/releases/tag/v2.4.0))
- BuildKit v0.33.1 ([release](https://github.com/moby/buildkit/releases/tag/v0.33.1))
- helm v3.22.0 (`https://get.helm.sh/helm-v3.22.0-linux-arm64.tar.gz` returns HTTP 200)
- yq ([`yq_linux_arm64`](https://github.com/mikefarah/yq/releases/latest))
- gVisor apt repo (`Architectures: amd64 arm64` in its [Release file](https://storage.googleapis.com/gvisor/releases/dists/release/Release))
- NVIDIA Container Toolkit ([arm64 Packages](https://nvidia.github.io/libnvidia-container/stable/deb/arm64/Packages))

## Q4 and Q5: Python packages, ARM and GB10

Method: I parsed `uv.lock` for every package's wheels. I evaluated `uv export --extra <x>` per extra with `platform_machine == 'aarch64'`. I read the `Requires-Dist` of each aarch64 wheel from its PyPI PEP 658 metadata. Only three locked packages lack a cp312/abi3/py3 aarch64 wheel: `triton 3.4.0`, `xformers 0.0.32.post1` and `miniaudio 1.71`. miniaudio is only pulled in by `mlx-vlm` on macOS, so it does not matter.

Today the extras resolve as follows:

| Extra | Resolves to |
|---|---|
| `hf` | torch 2.13.0, vLLM 0.30.0, triton 3.7.1 |
| `evaluate` | torch 2.13.0, triton 3.7.1 |
| `unsloth` | torch 2.8.0, vLLM 0.11.0, triton 3.4.0, transformers 5.5.0, TRL 0.24.0 |

| Package (lock) | Used by | Linux aarch64 + CUDA? | ARM verdict | GB10 (sm_121, CUDA 13) |
|---|---|---|---|---|
| torch 2.13.0 | hf, evaluate | yes: 407 MB aarch64 wheel requiring `cuda-toolkit==13.0.3`, cuDNN cu13, NCCL cu13 ([PyPI](https://pypi.org/pypi/torch/2.13.0/json)) | works at our pin | yes. The aarch64 cu13.0 builds carry SASS for 8.0;9.0;10.0;11.0;12.0, and release builds ship no PTX ([build_env_setup.py](https://github.com/pytorch/pytorch/blob/v2.13.0/.ci/manywheel/build_env_setup.py#L72-L89)). sm_120 cubins run on 12.1 (see the note below this table), and torch's own compat table maps 120 to "12.x, x≥0" ([torch/cuda](https://github.com/pytorch/pytorch/blob/v2.13.0/torch/cuda/__init__.py#L319-L345)) |
| torch 2.8.0 | unsloth | **no.** The PyPI aarch64 wheel is the 97 MB CPU build: all `nvidia-*` and `triton` deps carry `platform_machine == "x86_64"` ([PyPI](https://pypi.org/pypi/torch/2.8.0/json)). A CUDA aarch64 build exists only as `+cu129` on [download.pytorch.org](https://download.pytorch.org/whl/cu129/torch/) | PyPI ships aarch64 CUDA torch **from 2.11.0** (CUDA 13.0). 2.9.0 and 2.10.0 are still CPU-only on PyPI. Fix by relocking (see Q6) | 2.8 cu129 aarch64: `8.0;9.0;10.0;12.0` ([CI script](https://github.com/pytorch/pytorch/blob/v2.8.0/.ci/aarch64_linux/aarch64_ci_build.sh#L6-L8)). Not needed after the relock |
| triton 3.7.1 | hf, evaluate | yes ([PyPI](https://pypi.org/pypi/triton/3.7.1/json)) | works at our pin | yes. It uses a bundled ptxas 13.1.80 for every arch ≥ 100 ([toolchain](https://github.com/triton-lang/triton/blob/v3.7.1/cmake/nvidia-toolchain-version.json), [compiler.py](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/nvidia/backend/compiler.py#L34-L35)) and targets `sm_121a` ([L99-L103](https://github.com/triton-lang/triton/blob/v3.7.1/third_party/nvidia/backend/compiler.py#L99-L103)) |
| triton 3.4.0 | unsloth (required unconditionally by torch 2.8 aarch64 via the lock, plus unsloth, unsloth-zoo, cut-cross-entropy) | **no aarch64 wheel on PyPI**, only x86_64 ([PyPI](https://pypi.org/pypi/triton/3.4.0/json)); `uv sync --frozen` fails here. An aarch64 wheel exists on [download.pytorch.org/whl/triton](https://download.pytorch.org/whl/triton/) | PyPI aarch64 wheels **from 3.5.0** ([PyPI](https://pypi.org/pypi/triton/3.5.0/json)). Gone after the relock | bundles ptxas 12.8 only ([toolchain](https://github.com/triton-lang/triton/blob/v3.4.0/cmake/nvidia-toolchain-version.json)), not checked further |
| vLLM 0.30.0 (wheel) | hf | yes: `manylinux_2_28_aarch64`, requires torch==2.13.0 and `nvidia-cutlass-dsl[cu13]` ([PyPI](https://pypi.org/pypi/vllm/0.30.0/json)) | works at our pin | yes, same build as the image (arch list incl. 12.0, CUDA 13.0.2). It detects UMA GPUs ("GH200, DGX Spark") and reads free memory from `psutil` instead of `cudaMemGetInfo` ([mem_utils.py](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/utils/mem_utils.py#L141-L150)) |
| vLLM 0.11.0 | unsloth | aarch64 wheel exists, but it pins torch==2.8.0 (CPU on PyPI aarch64) ([PyPI](https://pypi.org/pypi/vllm/0.11.0/json)) | no usable build. vLLM pairs with CUDA aarch64 torch from PyPI **from 0.20.0** (torch 2.11.0). We use 0.30.0 after the relock | n/a |
| bitsandbytes 0.50.2 | hf, unsloth | yes: aarch64 wheel with `libbitsandbytes_cuda118…cuda132.so` (wheel contents) | works at our pin | yes. The ARM64 CUDA 13 builds target `75;80;90;100;110;120;121` ([build-cuda.sh](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.50.2/.github/scripts/build-cuda.sh#L9-L21)) |
| flashinfer-python 0.6.18.post1 | hf (via vLLM) | pure Python wheel + JIT; prebuilt `flashinfer-jit-cache` has cu129/cu130 aarch64 wheels ([GitHub release](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.6.18.post1)) | works at our pin | yes. README lists "SM 12.0, 12.1: RTX 50 series, DGX Spark" ([README](https://github.com/flashinfer-ai/flashinfer/blob/v0.6.18.post1/README.md?plain=1#L73)) |
| nvidia-cutlass-dsl 4.7.1, cuda-toolkit 13.0.3, cuda-bindings 13.4.3 | hf, evaluate | yes (py3-none-any metapackages, or aarch64 wheels) | works at our pin | CUDA 13 |
| unsloth 2026.9.14 / unsloth-zoo 2026.9.9 | unsloth | pure Python. They pin `torch<2.13`, `trl<=0.24`, `transformers<=5.5` ([PyPI](https://pypi.org/pypi/unsloth/2026.9.14/json)), which forces the dead torch 2.8 stack | **works from 2026.10.1** (released 2026-10-06; allows `torch<2.15`, `trl<=1.13`, `transformers<=5.17`) ([PyPI](https://pypi.org/pypi/unsloth/2026.10.1/json)). With our pin, an aarch64-only resolve would also work via vLLM 0.23 / torch 2.11, but our universal lock picks vLLM 0.11 | Unsloth documents DGX Spark officially, though its recipe uses the NGC PyTorch container and builds xformers from source ([docs](https://docs.unsloth.ai/basics/fine-tuning-llms-with-nvidia-dgx-spark-and-unsloth)). Our pip-based path is **not verified on GB10** |
| xformers 0.0.32.post1 | unsloth | no aarch64 wheel ([PyPI](https://pypi.org/pypi/xformers/0.0.32.post1/json)) | not needed: Unsloth requires it only on `x86_64`/`AMD64` (marker in [requires_dist](https://pypi.org/pypi/unsloth/2026.10.1/json)), and vLLM 0.11 does too. On ARM, Unsloth runs without xformers | n/a |
| cut-cross-entropy 25.1.1, torchao 0.18.0 | unsloth | py3-none-any wheels | works at our pin | runs on triton/torch |
| lm-eval 0.4.13, evalscope 1.12.0, guidellm 0.7.4, llmcompressor 0.14.0, speculators 0.8.0, trl, peft, transformers, mlflow-skinny, optuna | evaluate / hf | pure Python (py3-none-any) | works at our pin | inherited from torch/vLLM |
| BFCL venv (`bfcl-eval==2026.3.23` + soundfile, unlocked) | stages image | `uv pip compile --python-platform aarch64-manylinux_2_28 --only-binary :all:` resolves cleanly (torch 2.14.1 cu13, triton 3.8.0, tree-sitter 0.21) | works at our pin | via torch |
| xgrammar, cuda-bindings, numpy, tokenizers, etc. (all other native deps in `uv.lock`) | all | every locked package except the three above has a cp312/abi3 aarch64 wheel | works at our pin | |

**GB10 binary compatibility.** NVIDIA lists GB10 (DGX Spark) as compute capability **12.1** ([CUDA GPUs](https://developer.nvidia.com/cuda-gpus)). "A cubin generated for a certain compute capability is supported to run on any GPU with the same major revision and same or higher minor revision" ([Blackwell compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)), so the sm_120 builds above run on sm_121.

**Packages that ship only sdists** (they compile at install time on any arch): antlr4-python3-runtime 4.9.3, crcmod 1.7, jieba 0.42.1, kfp-server-api 2.17.0, langdetect 1.0.9, oss2 2.19.1, rouge-score 0.1.2, sqlitedict 2.1.0, word2number 1.1, zhconv 1.4.3. All are pure Python except crcmod, which has an optional C extension. The stages image installs gcc anyway (`packages/stages/Dockerfile:13`), so these behave exactly as on x86. None is ARM-specific.

**Unified memory (Q5).** DGX Spark has 128 GB LPDDR5x shared by CPU and GPU ([hardware](https://docs.nvidia.com/dgx/dgx-spark/hardware.html)). NVIDIA describes `nvidia-smi` showing "Memory-Usage: Not Supported" as expected on iGPUs, and notes that `cudaMemGetInfo` under-reports allocatable memory ([known issues](https://docs.nvidia.com/dgx/dgx-spark/known-issues.html)). vLLM 0.30 compensates for this (row above). Our code never reads GPU memory itself; it only passes `gpu_memory_utilization` through. The open questions are about our defaults:

- **Endpoints** take `SERVING_GPU_MEMORY_UTILIZATION = 0.9` (`packages/core/src/mlp_core/config.py:409`). On GB10 that is about 115 GB of the RAM that k3s, Postgres, SeaweedFS, MLflow and the Stage pods also need.
- **The Unsloth backend's in-process vLLM** takes `vllm_gpu_memory_utilization: 0.3` (`config.py:117`). It shares that 128 GB with the trainer.

Inferred, not verified: `psutil` inside a pod reads the host's `/proc/meminfo`, not the pod's cgroup limit.

## Q1: Intel/AMD assumptions in our code

| Where | What | Fix |
|---|---|---|
| `install.sh:39` | `nerdctl-$version-linux-amd64.tar.gz` | use `$(dpkg --print-architecture)`, which yields `amd64`/`arm64`, the same naming the four projects use; `install.sh:31` already does this for gVisor |
| `install.sh:47` | `buildkit-$version.linux-amd64.tar.gz` | same |
| `install.sh:65-66` | `helm-…-linux-amd64.tar.gz` and `linux-amd64/helm` | same |
| `deploy/values.sh:23` | `yq_linux_amd64` | same |
| `install.sh:111-113`, `values.sh:22` | install only `if ! command -v …`, so **the amd64 binaries already on the VM stay** after the fix | remove them on the VM once (`/usr/local/bin/{nerdctl,yq,helm}`, `/usr/local/bin/buildkit*`, `buildctl`), or reinstall when `file` shows the wrong arch |
| `uv.lock` / `packages/stages/pyproject.toml:14` | the `unsloth` extra resolves to an x86-only stack (Q4) | relock (Q6) |
| KFP manifests (upstream) | `kfp-metadata-writer` and the ML Metadata server are amd64-only (Q3) | Q6 |
| `.github/workflows/checks.yml:6,18,36` | CI runs only on `ubuntu-latest` (x86) | optional ARM job (Q6) |

Everything else is arch-neutral:

- **Dockerfiles** take base images by multi-arch tag, and `nerdctl build` passes no `--platform`.
- **The chart** has no `nodeSelector` and no arch labels.
- **Stage and API code** has no `platform.machine()` checks.
- **The Web UI lockfile** carries `linux-arm64(-musl)` optional binaries for biome, rolldown, lightningcss and the native TypeScript compiler, just as it does for x64.
- **`packages/stages/Dockerfile:15-18`** (the libcuda shim) is WSL-specific and harmless on ARM.

## Q2: The QEMU crash

**Confirmed (from code and sources):**

- On every host, `install.sh` downloads the **x86-64** builds of nerdctl, buildkitd/buildctl and helm (`install.sh:39,47,65`), and `values.sh:23` does the same for yq. It never checks the CPU.
- A Linux kernel can only execute a foreign-arch ELF if a `binfmt_misc` handler for it is registered, typically `qemu-x86_64` from qemu-user ([binfmt-misc docs](https://docs.kernel.org/admin-guide/binfmt-misc.html)). Without one, the very first call fails with "Exec format error".
- The exact text `QEMU internal SIGSEGV {code=…, addr=…}` is printed by qemu-user's host signal handler ([linux-user/signal.c](https://gitlab.com/qemu-project/qemu/-/blob/master/linux-user/signal.c), `error_report("QEMU internal SIG%s {code=%s, addr=%p}", …)`). It means QEMU itself faulted while translating a guest program, not that the guest program crashed. So some x86-64 process on the VM really was running under qemu-user.

**Inferred (likely, not verified on the VM):**

- The VM has a `qemu-x86_64` binfmt handler, otherwise the amd64 binaries could not have run and built "some images". The process that crashed was most likely **buildkitd**. It is the long-running, heavy x86 process in the build (pulling, snapshot diffs, `COPY`, layer compression of multi-GB torch layers). nerdctl is only a thin client.
- The **build itself probably targeted arm64**, so `RUN` steps (uv, gcc) ran natively. BuildKit's containerd worker takes its platforms from the containerd it talks to ([containerd.go](https://github.com/moby/buildkit/blob/v0.33.1/worker/containerd/containerd.go#L117-L134)), which is k3s's native arm64 containerd. The Dockerfile frontend then defaults to the worker's first platform ([dockerui/config.go](https://github.com/moby/buildkit/blob/v0.33.1/frontend/dockerui/config.go#L163-L168)).
- So the suspicion is **confirmed in substance**: amd64 `buildkitd`/`nerdctl` ran under QEMU, and QEMU crashed. Installing the arm64 binaries removes QEMU from the path entirely.

**To turn the inferences into facts on the VM:**

```sh
file /usr/local/bin/nerdctl /usr/local/bin/buildkitd /usr/local/bin/yq /usr/local/bin/helm
ls /proc/sys/fs/binfmt_misc/
journalctl -u buildkit | grep -i qemu
```

## Q6: Effort, changes, upkeep

### Concrete changes

1. **Arch-aware downloads.** In `install.sh:39,47,65-66` and `deploy/values.sh:23`, replace `amd64` with `$(dpkg --print-architecture)` (one variable, about 5 lines). Effort: **0.5 day**.
2. **Unsloth relock.** In `packages/stages/pyproject.toml:14`, change `unsloth>=2026.9` to `unsloth>=2026.10.1`. Change `vllm>=0.11` to `vllm==0.30.0`, the version TRL and the Endpoints already use, which makes the comment's "newest that runs with them" true again. Then run `uv lock -P unsloth -P unsloth-zoo -P vllm -P torch -P triton -P trl -P transformers`.
   - I tried this on a scratch copy of the workspace. The unsloth extra becomes **unsloth 2026.10.1, vLLM 0.30.0, torch 2.13.0, triton 3.7.1, TRL 1.13.0, transformers 5.17.0** on both x86_64 and aarch64. hf moves TRL 1.14.1 → 1.14.2 and transformers 5.18.0 → 5.17.0. `evaluate` is unchanged.
   - This is a TRL 0.24 → 1.13 jump for the Unsloth backend (`packages/stages/src/mlp_stages/finetune/backends/unsloth.py`), so it needs a full re-test **on x86 too**.
   - Effort: **1–2 days**, mostly testing.
3. **Drop `kfp-metadata-writer`.** Add a `$patch: delete` for the Deployment to `deploy/kfp/kustomization.yaml:5-26`, next to the existing Secret deletion. It only serves v1 pipelines. Effort: **0.25 day**.
4. **ML Metadata server (the blocker).** Pick one option:
   - **a. Emulate one pod.** Keep the amd64 image and run it via the VM's `qemu-x86_64` binfmt handler. It is a small C++ gRPC server with light load. Unverified: whether k3s's containerd pulls and starts a single-arch amd64 image on an arm64 node, and how stable it is under QEMU. Effort: **0.5–1 day** to try.
   - **b. Build it ourselves.** Build `ml_metadata_store_server` for arm64 from google/ml-metadata (patch the x86 Bazel installer in its Dockerfile) and pin it via the kustomize `images:` override. Another image to build and maintain. Effort: **1–3 days**, outcome uncertain.
   - **c. Wait for KFP without ML Metadata** (merged on master as [#13986](https://github.com/kubeflow/pipelines/pull/13986), not in 2.18). That is a KFP major upgrade, and its release date is unknown.
5. **GB10 memory defaults.** Lower `SERVING_GPU_MEMORY_UTILIZATION` (`config.py:409`), or better make it a platform setting in `deploy/values.yaml` `settings:` so each host sets its own value (the guidelines want constants in env files). Check `vllm_gpu_memory_utilization` (`config.py:117`) against unified memory as well. Effort: **0.5 day**.
6. **Try-run on the VM and fix what breaks.** This means first native builds of the stages/trainer images (multi-GB), then smoke-testing every Stage and an Endpoint: finetune hf + unsloth, grpo with colocated vLLM, quantize, speculate, evaluate incl. BFCL, the Sandbox under gVisor arm64. Effort: **2–3 days**.
7. **Optional: an ARM CI job** on `ubuntu-24.04-arm` in `.github/workflows/checks.yml` that runs `uv sync --frozen --package mlp-stages --extra <x>` for each extra. It would catch the next "no aarch64 wheel" lock before an install does. Effort: **0.5 day**.

**Total: about 6–9 days**, with option 4a; option 4b adds up to 2 more. No code outside `install.sh`, `values.sh`, the KFP component, the lock/pyproject and two config defaults needs to change.

### Features that might be Intel/AMD-only

- **Unsloth with xformers.** On ARM, Unsloth runs without it (by design of its own markers). Speed and memory impact on GB10 are unverified. Unsloth's own DGX Spark recipe builds xformers from source in an NGC container.
- **Kubeflow's ML Metadata**, until option 4 is settled. It is not a feature we use directly, but KFP v2 runs need it.
- Nothing in vLLM, TRL/PEFT, bitsandbytes, lm-eval, EvalScope, GuideLLM, llm-compressor, speculators, BFCL or gVisor is amd64-only at our pins.

### Ongoing upkeep of a second CPU type

- **Every lock bump** must still produce aarch64 CUDA wheels. Today's `unsloth` extra is exactly the failure mode: x86 resolves fine while ARM gets a CPU torch and a missing triton wheel. The optional CI job (change 7) makes this automatic. Without it, budget a manual check per bump.
- **Every KFP upgrade** needs its image list re-checked. KFP already excludes images from arm64 builds.
- **Two hosts to smoke-test** for GPU paths (sm_121 + unified memory vs. discrete x86 GPUs). Expect roughly **+0.5 day per upgrade round**.
- **No multi-arch registry work.** `install.sh` builds every image locally on the host it installs, so each host simply builds its own arch.

### Recommendations

- Do changes 1–3 and 5 in the branch for the planned try-run. Try option 4a first: it is the cheapest, and the try-run shows whether it holds.
- Bump Unsloth to ≥ 2026.10.1 even if ARM is dropped. It moves the trainer-unsloth image onto the same torch/vLLM/CUDA 13 stack as everything else and removes the separate torch 2.8 / CUDA 12.8 world from the lock.
- Revisit 4c when KFP ships its ML-Metadata-free release, and delete any workaround then.
- Not verified here (needs the try-run): Unsloth training and colocated vLLM on GB10, the amd64 ML Metadata pod on an arm64 node, gVisor on the VM's kernel, and real memory behaviour of several GPU pods sharing unified memory.
