# Dense-to-MoE

Turns a dense language model into a mixture of experts by benchmarking it and grouping
FFN neurons that fire together into experts.

## Structure

```text
src/
├── main.py              # pipeline: download, benchmark, summarize, record activations
├── utils.py             # run directory and log output
├── evaluation/
│   ├── evaluate.py      # benchmark suite
│   └── summary.py       # Markdown summary with scores and tokens/s
└── inference/
    ├── server.py        # GGUF download and llama.cpp server
    └── activations.py   # replay through the original model, record FFN masks
scripts/
└── benchmark_inference.py  # llama-server tuning
config.toml              # run configuration
benchmark.toml           # tuning search ranges per GPU
logs/runs/<run-id>/      # Inspect logs and summary (generated)
data/activations/        # recorded masks (generated)
```

## Run

Requires Docker Compose and the NVIDIA Container Toolkit.

```bash
docker compose up -d --build
docker compose logs -f
```

Configure the run in `config.toml`:

```toml
model = "Qwen/Qwen3.8-27B"  # original model, its GGUF is unsloth/<name>-GGUF
percentage = 10             # share of each benchmark's samples to run
log_activations = true

[server.v100]               # llama-server settings, picked by matching the GPU name
quant = "UD-Q4_K_S"
context = 98304             # tokens per slot
slots = 4
kv = "q4_0"
draft = 2                   # optional MTP draft tokens, with optional p_min and draft_ubatch
```

Scores go to `logs/runs/<run-id>/summary.md`, activations to `data/activations/<run-id>/`.

## Benchmarks

Terminal-Bench 2.1, DeepSWE, Terminal-Bench-Science, GPQA Diamond, JobBench and MMMLU run in
this order. JobBench only runs if a judge model is set in `.env`:

```bash
JUDGE_API_BASE=https://api.fireworks.ai/inference/v1
JUDGE_MODEL=accounts/fireworks/models/<model>
JUDGE_API_KEY=<key>
```

## Tune inference

```bash
docker compose -f benchmark.compose.yaml up --build
```

Benchmarks the llama-server configurations in `benchmark.toml`; copy the winner from
`logs/inference/<run-id>/` into `[server.<gpu>]` in `config.toml`.
