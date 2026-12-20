ARG GPU

FROM nvidia/cuda:13.4.1-devel-ubuntu24.04 AS sm80
ENV COMPUTE_CAPABILITY=sm80

FROM sm80 AS h100
FROM sm80 AS a100

# The V100 (sm_70) runs the 1Cat vLLM fork, whose wheel is built for CUDA 12.8.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS v100
ENV COMPUTE_CAPABILITY=sm70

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

WORKDIR /app
COPY pyproject.toml uv.lock ./
ENV UV_LINK_MODE=copy
RUN --mount=type=cache,target=/home/app/.cache/uv \
    uv sync --locked --no-dev --no-install-project --extra "$COMPUTE_CAPABILITY"
# GSQ and RCO are no packages, so moe.quant imports their code from here, at the commits it was
# written against.
ADD https://github.com/IST-DASLab/GSQ.git#03fc16484c369e3127225615d5e03e8d3a6043e3 /opt/gsq
ADD https://github.com/IST-DASLab/RCO.git#9a1e09c07d468109cbe60a1b87d5036034a79d10 /opt/rco
COPY config config
COPY src src
RUN uv sync --locked --no-dev --extra "$COMPUTE_CAPABILITY" --no-build-isolation

ENV PATH=/app/.venv/bin:$PATH
ENV PYTHONPATH=/app/src:/opt/gsq:/opt/rco/src
ENV PYTHONUNBUFFERED=1
ENV FORCE_COLOR=1

# Kernels compile at first start, because there is no GPU during the build.
# These caches default to outside ~/.cache, which compose keeps per GPU.
ENV TILELANG_CACHE_DIR=/home/app/.cache/tilelang
ENV TORCHINDUCTOR_CACHE_DIR=/home/app/.cache/inductor
ENV TRITON_CACHE_DIR=/home/app/.cache/triton

# The NVIDIA entrypoint only prints a banner.
ENTRYPOINT []
