ARG GPU

FROM nvidia/cuda:13.4.1-devel-ubuntu24.04 AS sm80
COPY --from=ghcr.io/ggml-org/llama.cpp:server-cuda13-b11960 /app /opt/llama
ENV COMPUTE_CAPABILITY=sm80

FROM sm80 AS h100
FROM sm80 AS a100

# CUDA 12 is the newest that llama.cpp still builds for the V100 (sm_70).
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS sm70
COPY --from=ghcr.io/ggml-org/llama.cpp:server-cuda12-b11960 /app /opt/llama
ENV COMPUTE_CAPABILITY=sm70

FROM sm70 AS v100

FROM ${GPU}

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
    python3.12 python3.12-dev gcc g++ ca-certificates git git-lfs libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv
# Inspect starts sandboxes through the host's Docker socket.
COPY --from=docker:29.9.3-cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker:29.9.3-cli /usr/local/libexec/docker/cli-plugins /usr/local/libexec/docker/cli-plugins

RUN mkdir -p /home/app && chmod 777 /home/app
ENV HOME=/home/app
ENV USER=app

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-cache --extra "$COMPUTE_CAPABILITY"
COPY config config
COPY src src

ENV PATH=/app/.venv/bin:/opt/llama:$PATH
ENV LD_LIBRARY_PATH=/opt/llama:$LD_LIBRARY_PATH
ENV PYTHONPATH=/app:/app/src
ENV PYTHONUNBUFFERED=1
ENV FORCE_COLOR=1

# Kernels compile at first start, because there is no GPU during the build.
# These caches default to outside ~/.cache, which compose keeps per image.
ENV TILELANG_CACHE_DIR=/home/app/.cache/tilelang
ENV TORCHINDUCTOR_CACHE_DIR=/home/app/.cache/inductor
ENV TRITON_CACHE_DIR=/home/app/.cache/triton

# The NVIDIA entrypoint only prints a banner.
ENTRYPOINT []
