# Dense-to-MoE

Evaluation pipeline for local language models with Inspect AI.

## Layout

```text
config.toml      Model, sample percentage, activation logging
compose.yaml     Container setup incl. GPU and host mounts
src/main.py      Entrypoint
src/inference/   Inference server and activation capture
src/evaluation/  Benchmark suite
Dockerfile       Runtime image
logs/            Inspect logs (host)
data/            Activations and GDPval deliverables (host)
.cache/          Model and benchmark caches (host)
```

## Run

Prerequisites: Docker with Compose and the NVIDIA Container Toolkit.

```bash
docker compose up -d --build
docker compose logs -f
```

This builds the image, enables GPU access, and sets up all host mounts.
Results are written to `logs/`, `data/`, and `.cache/` on the host. Progress,
errors, and a runtime summary are printed in color in the terminal.

The Docker socket is mounted because the benchmarks start their own Inspect
sandboxes. The container therefore has broad host access; only run trusted
code.

Configuration in `config.toml`:

```toml
model = "Qwen/Qwen3.8-27B"
percentage = 10
log_activations = true
```

```bash
docker compose logs -f
docker compose down
```
