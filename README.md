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
    ├── server.py        # model download and inference server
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

H100 automatically uses the official Qwen FP8 checkpoint in `vllm/vllm-openai:latest`;
V100 uses llama.cpp. Both profiles are selected from `config.toml`.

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

Benchmarks the inference configurations in `tuning.toml`; copy the winner from
`logs/inference/<run-id>/` into `[server.<gpu>]` in `config.toml`.

Tuning reports warm aggregate output tokens/s; it does not fill the configured context limit.
