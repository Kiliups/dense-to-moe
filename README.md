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

Compares quantization, KV cache, slots, context and prompt caching from `benchmark.toml`.
Each slot runs two turns of the first HLE sample, generating 2,048 tokens per turn.
Configurations retain the decode-throughput × context ranking; prompt processing time
does not affect that ranking. Per-slot timings, cached/processed prompt-token counts and
end-to-end throughput are saved alongside each server log as JSON. This checks same-slot
conversation reuse, not host-cache eviction or cross-slot restoration.

MTP tests try draft microbatches of 512, 256 and 128 on OOM before moving to the next base
configuration. The first successful microbatch is kept for each draft width/probability;
other failures still stop that base configuration. Apply the winner to `[server]` in
`config.toml`, including `draft_ubatch` and `cache_prompt`. `cache_ram` controls the host
prompt-cache budget in MiB; the default remains 32768. Checkpoint settings are unchanged.
