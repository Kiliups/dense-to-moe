# Dense-to-MoE

Turns a dense language model into a mixture of experts by benchmarking it and grouping
FFN neurons that fire together into experts.

## Structure

```text
src/
├── benchmark/           # benchmark the original model
│   ├── main.py          # download, serve, run suite, summarize
│   ├── suite.py         # benchmark tasks and evaluation
│   └── summary.py       # Markdown summary with scores and tokens/s
├── moe/                 # turn the original model into a MoE
│   ├── main.py          # record activations of the latest benchmark run
│   └── activations.py   # replay through the original model, record FFN masks
├── tuning/
│   └── main.py          # inference server tuning
└── shared/
    ├── server.py        # model download and llama.cpp/vLLM servers
    └── utils.py         # run directory and log output
config.toml              # run configuration
tuning.toml              # tuning search ranges per GPU
logs/runs/<run-id>/      # Inspect logs and summary (generated)
data/activations/        # recorded masks (generated)
```

## Run

Requires Docker Compose and the NVIDIA Container Toolkit.

```bash
docker compose up -d --build benchmark
docker compose logs -f benchmark
```

On H100, build on the official vLLM image instead:

```bash
SERVER_IMAGE=vllm/vllm-openai:latest docker compose up -d --build benchmark
```

The H100 profile serves the official [Qwen FP8 checkpoint](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)
under the original model name. vLLM runs in its image's Python environment; the pipeline
and activation replay keep their separate locked environment. The V100 profile uses
llama.cpp and Unsloth GGUF with the default image.

The H100 settings enable FP8 KV, prefix caching and chunked prefill, leave CUDA graphs
and kernel selection enabled, and use Qwen's `qwen3` reasoning and `qwen3_coder` tool
parsers. Generation defaults follow the model card: temperature 1.0, top-p 0.95,
top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. Thinking settings
remain the checkpoint defaults. See the [official recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B).

The official image's CUDA compatibility mode is enabled for the R570 datacenter
driver. On newer drivers it can be disabled with `VLLM_ENABLE_CUDA_COMPATIBILITY=0`.
Hugging Face weights and vLLM compilation artifacts are cached across runs.
See the [vLLM Docker guide](https://docs.vllm.ai/en/latest/deployment/docker/).

Configure the run in `config.toml`:

```toml
model = "Qwen/Qwen3.8-27B"  # original model, its GGUF is unsloth/<name>-GGUF
percentage = 10             # share of each benchmark's samples to run

[server.v100]               # llama-server settings, picked by matching the GPU name
quant = "UD-Q4_K_S"
context = 98304             # tokens per slot
slots = 4
kv = "q4_0"
draft = 2                   # optional MTP draft tokens, with optional p_min and draft_ubatch
```

Scores go to `logs/runs/<run-id>/summary.md`.

The H100 profile is configured separately:

```toml
[server.h100]
backend = "vllm"
quant = "Qwen/Qwen3.8-27B-FP8"
context = 196608
slots = 16
kv = "fp8"
batched_tokens = 8192
memory_utilization = 0.9
```

For vLLM, `context` is the maximum input plus output length per request, and `slots`
caps concurrent sequences. Cache blocks are shared dynamically; sixteen full 196K
independent contexts are not guaranteed to fit. FP8 weight accuracy does not establish
FP8 KV accuracy: validate long-context task scores separately. Optional `draft = 3`
enables the checkpoint's MTP head; leave it unset for the initial baseline.

## MoEfication

```bash
docker compose up --build moe
```

Replays the latest benchmark run through the original model and records its activations to
`data/activations/<run-id>/`.

## Benchmarks

Terminal-Bench 2.1, DeepSWE, Terminal-Bench-Science, GPQA Diamond, JobBench and MMMLU run
concurrently. JobBench only runs if a judge model is set in `.env`:

```bash
JUDGE_API_BASE=https://api.fireworks.ai/inference/v1
JUDGE_MODEL=accounts/fireworks/models/<model>
JUDGE_API_KEY=<key>
```

## Tune inference

```bash
docker compose up --build tuning
```

For H100:

```bash
SERVER_IMAGE=vllm/vllm-openai:latest docker compose up --build tuning
```

Benchmarks the configurations in `tuning.toml`; copy the winner from
`logs/inference/<run-id>/` into `[server.<gpu>]` in `config.toml`.

The H100 search holds the required context limit fixed and varies concurrency,
batched-token budget and optional MTP. V100 retains its GGUF and llama.cpp search.
Each configuration warms up one concurrent batch, then measures three batches using
standard completion-token usage divided by wall time, including prompt processing
and HTTP overhead. Prefix reuse is enabled for both servers, and every request uses
the same HLE prompt. This measures warm aggregate output throughput; it does not
exercise the configured long-context limit or replace full task-quality evaluation.

GPU-free server and tuning checks:

```bash
uv run --locked python -m unittest discover -s tests
```
