# Dense-to-MoE

Turns a dense language model into a mixture of experts. A quantized GGUF version of the
model is run on a benchmark suite with Inspect AI and llama.cpp. The benchmark calls are
then replayed through the original model to record which FFN neurons fire together.
These activations are used to group the neurons into experts.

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
config.toml              # run configuration
Dockerfile, compose.yaml # container setup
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
model = "unsloth/Qwen3.8-27B-GGUF"  # GGUF used for the benchmarks
base_model = "Qwen/Qwen3.8-27B"     # original model the activations are recorded from
percentage = 10                     # share of each benchmark's samples to run
log_activations = true
```

Scores go to `logs/runs/<run-id>/summary.md`, activations to `data/activations/<run-id>/`.

## Tune inference first

```bash
docker compose -f benchmark.compose.yaml up --build
```

Finds the llama-server configuration that finishes the full suite fastest. A 100% run
always has more samples waiting than slots, so it measures aggregate decode throughput
with every slot busy, each continuing a ~32K-token prompt of HLE questions for 2,048
tokens. It tunes one factor at a time and keeps the best: the Q4 weight file, then KV
cache type with slots, then MTP width, then MTP p-min (about 23 server runs). Apply the
winner via the constants in `src/inference/server.py`.
