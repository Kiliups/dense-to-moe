ARG SERVER_IMAGE=ghcr.io/ggml-org/llama.cpp:server-cuda
FROM ${SERVER_IMAGE}

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
COPY --from=docker:cli /usr/local/bin/docker /usr/local/bin/docker
COPY --from=docker:cli /usr/local/libexec/docker/cli-plugins /usr/local/libexec/docker/cli-plugins

WORKDIR /app
ENV PATH=/app:$PATH UV_LINK_MODE=copy UV_PYTHON=3.13 PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    UV_OVERRIDE="" UV_CACHE_DIR=/root/.cache/uv UV_INDEX_STRATEGY=first-index
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked

RUN git clone --depth 1 https://github.com/Job-Bench/job-bench-eval /opt/job-bench-eval \
    && cd /opt/job-bench-eval/harbor \
    && /app/.venv/bin/python -m jobbench_harbor.prepare

HEALTHCHECK NONE
ENTRYPOINT []
CMD ["uv", "run", "--locked", "python", "-m", "src.benchmark.main"]
