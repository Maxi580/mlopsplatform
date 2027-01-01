# Base images come from deploy/values.yaml via install.sh, which builds the last two stages here:
# `gpu` and `trainer-unsloth`.
ARG UV_IMAGE
ARG PYTHON_IMAGE
FROM ${UV_IMAGE} AS uv

FROM ${PYTHON_IMAGE} AS base
COPY --from=uv /uv /bin/uv
# Triton compiles a small C helper the first time it runs a kernel (torch's own ops, Unsloth).
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*
# It links with -lcuda, but on WSL the driver comes as libcuda.so.1 only; this libcuda.so says to
# take libcuda.so.1 from the driver's directory instead. Hosts that have libcuda.so never reach it.
RUN mkdir /opt/libcuda && echo 'INPUT(libcuda.so.1)' > /opt/libcuda/libcuda.so
ENV LIBRARY_PATH=/opt/libcuda
WORKDIR /app
# uv gives up after 30 s by default, which slow links hit on these images (~4.4 GB of wheels).
ENV UV_HTTP_TIMEOUT=10800
# Lets fetch download with Xet at full speed.
ENV HF_XET_HIGH_PERFORMANCE=1
ENV PATH="/app/.venv/bin:$PATH"
COPY pyproject.toml uv.lock ./

FROM base AS trainer-unsloth
# Dependencies before the code, so a code change rebuilds only the last layers.
RUN uv sync --frozen --no-dev --package mlp-stages --extra unsloth --no-install-workspace
COPY packages ./packages
RUN uv sync --frozen --no-dev --package mlp-stages --extra unsloth
# Unsloth reports usage statistics unless told not to.
ENV UNSLOTH_DISABLE_STATISTICS=1

FROM base AS gpu
RUN uv sync --frozen --no-dev --package mlp-stages --extra gpu --no-install-workspace
# speculators derives the draft layers' head_dim from the verifier when its config leaves it unset
# (Qwen2 does), then hands the unset value on anyway, which transformers refuses. The upstream fix
# is this one word; the grep fails the build once a release carries it, so this gets deleted.
RUN CLI="$(find /app/.venv -path '*/speculators/train/cli.py')" \
    && grep -q 'head_dim=head_dim,' "$CLI" \
    && sed -i 's/head_dim=head_dim,/head_dim=resolved_head_dim,/' "$CLI"
# EvalScope and BFCL pin libraries that clash with vLLM's, so each gets an environment of its own.
RUN for extra in evalscope bfcl; do UV_PROJECT_ENVIRONMENT=/opt/$extra \
      uv sync --frozen --no-dev --package mlp-stages --extra $extra --no-install-workspace || exit 1; \
    done
COPY packages ./packages
# They get the platform's code too, which drives EvalScope and BFCL.
RUN uv sync --frozen --no-dev --package mlp-stages --extra gpu \
    && for extra in evalscope bfcl; do UV_PROJECT_ENVIRONMENT=/opt/$extra \
      uv sync --frozen --no-dev --package mlp-stages --extra $extra || exit 1; \
    done
