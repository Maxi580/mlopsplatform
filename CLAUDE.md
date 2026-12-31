## What we're building

A Kubernetes-native MLOps platform to distill, finetune, quantize, evaluate and serve open-source LLMs. Components:

- **CLI / Web UI**: thin clients; users build a Pipeline Request and talk only to the API. They can also open the Kubeflow and MLflow UIs.
- **API** (FastAPI): one service, split into `finetuning` and `serving`. Validates the Pipeline Request, compiles it into a Kubeflow pipeline, tracks Pipelines, Datasets and Endpoints, and runs the GPU Queue. All decisions live here.
- **Stage entrypoints**: one container per Stage, run by Kubeflow; do the heavy lifting with TRL/PEFT, lm-eval and vLLM, log to MLflow, register outputs via the API.
- **Endpoints**: a name with its own key, Context Files, Scripts and model, served by vLLM; Endpoints on one Base Model share a server.
- **Endpoint Proxy**: checks keys, adds Context Files, runs Scripts around the model with the tool loop, routes, and traces every request.
- **Sandbox**: the only place untrusted Python runs (Scripts, RL rewards, generated benchmark code), under gVisor and without internet.
- **Installed, not ours**: Kubeflow Pipelines, MLflow, Postgres, SeaweedFS (one object store), Keycloak (login), Traefik (HTTPS).

Training and serving never use the GPU at the same time: a Pipeline pauses all Endpoints, and they come back when no Pipeline waits.

Details: spec #141 and its sub-issues #142–#161 (`gh issue view <n>`). It replaces #24, #25 and, where they disagree, #2–#23. Vocabulary: `CONTEXT.md`.

## The rewrite

The branch `rewrite` rebuilds the platform along spec #141, one ticket after the other. Until its last ticket (#161) is done:

- The code still holds parts the spec drops or replaces. The spec and `CONTEXT.md` describe the goal, not what every file does today.
- Fresh install only: no migrations, no compatibility code.
- Leave `README.md` and `docs/assets/architecture.svg` as they are; #161 updates them.

## Coding Guidelines

### Scope and Complexity

This is a small internal platform for one team. Keep the architecture and requirements as simple as possible; prefer the boring solution and small solution.
Humans should be able to understand it, so try to minimize lines of code without giving up quality/ features.

### Coding Best Practices

Judgement calls only. Anything a linter can check lives in the linter config.

#### Structure
- Each module/directory has one job; one should be able to only from the directory and filename understand what happens inside.
- Group code by domain concept (terms from CONTEXT.md), not by technical layer.

#### Naming
- File, function and variable names use the domain terms from CONTEXT.md.
- A function name says what it returns or does (`load_model_config`, not `process`/`handle`/`utils`).

#### Comments
- One line, explaining why the code is the way it is if necessary. Don´t do comments if they are unecessary because its obvious what happens.
- Don't put huge Docstrings at the beginning of files.
- Delete commented-out code; git keeps history.
- A function that runs several steps gets a one-line docstring saying what it returns, and a numbered one-line comment above each step, so it reads top to bottom:
  ```python
  def validate_pipeline_request(data, secrets, hugging_face):
      """The request with its Base Model pinned to a commit, or None and every error with its path."""
      # 1. The schema: required values, types, no unknown fields.
      ...
      # 2. The settings TRL/PEFT would receive, and no Secret value anywhere.
      ...
  ```
- Put the main function first in a file and its helpers below, in the order it calls them.

#### Size
- Reuse existing helpers before writing new ones.
- Prefer deleting code to adding configuration options.
- Keep everything as small as possible.

#### Constants
- Declare Constants in env files and not at the top of the file

## Tests

CI runs the full test suite on every push. Agents run only the test files they change, and ruff. Never run the full suite, `install.sh`, the platform or the Smoke Test yourself; the user runs the Smoke Test.

## Documentation

`README.md` is the only user-facing documentation; keep it true in the same commit as the change that alters it:
- "How it's built" and `docs/assets/architecture.svg`: a new or removed component, Stage or connection between them.
- "Install" and "Configuration and operating": install, upgrade, prerequisites or settings in `deploy/`.
- "CLI": a new, renamed or removed `mlp` command or option.
- "Your first model": a new tab, or a change to how a Pipeline is built or an Endpoint started in the Web UI.
- "Reference": a new Stage, algorithm, Script role or built-in.

Keep it short, in easy words, and written from the code.

## Agent skills

### Issue tracker

Issues are tracked in GitHub Issues on Maxi580/mlopsplatform, using the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default labels: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: one `CONTEXT.md` at the repo root. See `docs/agents/domain.md`.
