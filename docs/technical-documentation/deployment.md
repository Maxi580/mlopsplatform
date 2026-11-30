# Deployment

[← Overview](index.md)

SLM Factory runs on one Ubuntu machine (or WSL) with an NVIDIA GPU. One script installs everything: Kubernetes, the platform and the tools it builds on.

## What you need

- Ubuntu or WSL, Intel/AMD or ARM, with systemd.
- An NVIDIA GPU with driver 580 or newer (`nvidia-smi` must work).

## Install

```sh
git clone https://github.com/Maxi580/mlopsplatform && cd mlopsplatform
./install.sh dev
```

The script:

1. installs what the machine is missing: k3s (Kubernetes), nerdctl + BuildKit, the NVIDIA container toolkit, gVisor, helm, yq;
2. builds the platform's images;
3. deploys the platform with its Helm chart (`deploy/chart`), plus Kubeflow Pipelines, MLflow, Postgres, SeaweedFS and Traefik;
4. asks once for the shared password;
5. prints the URLs and the path to `ca.crt`, the platform's own HTTPS certificate. Import it into your OS trust store once.

**On a server or cloud VM**, set `domain` in `deploy/values-prod.yaml` to a DNS name pointing at the machine, open port 443 and run `./install.sh prod`.

## Open the platform

Everything is behind one address and one login:

| Path | What |
|---|---|
| `https://<domain>/` | Web UI |
| `/pipeline/` | Kubeflow UI: Pipeline graphs and logs |
| `/mlflow/` | MLflow UI: metrics, models, Request Traces |
| `/serving/<id>/v1` | an Endpoint (opened by its Endpoint Key, not the login) |
| `/router/v1` | the Router, while it is on (opened by the Router Key) |

From your laptop, use an SSH tunnel and open `https://localhost:8443/`:

```sh
ssh -L 8443:<node IP>:443 <user>@<host>
```

## Upgrade, reset, uninstall

| Task | How |
|---|---|
| Upgrade | Run `./install.sh dev` again. Running Pipelines are cancelled and Endpoints stopped; all data is kept. |
| Reset the password | `kubectl -n mlp exec -it deploy/api -- set-password` |
| Uninstall | `./uninstall.sh` deletes the platform and all its data; k3s and the driver stay. |

## Check that it works

Start the **Smoke Test** from the Web UI or with `mlp smoke-test`. It runs every Stage and algorithm on a tiny model and passes if nothing fails.

## Settings

All platform settings live in `deploy/values.yaml`: disk sizes, GPU sharing, limits and image versions. `deploy/values-dev.yaml` and `values-prod.yaml` hold only what differs per machine.
