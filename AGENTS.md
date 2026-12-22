# Agent guide

The goal is an MoE that matches the dense INT4 model on the benchmarks. Any speedup or cost saving should preserve benchmark performance.

## Code

* Prefer clarity over brevity. Let names and structure explain the code.
* Use comments and docstrings sparingly. Keep them short and only explain decisions or constraints that are hard to infer.
* Keep changes small and follow existing conventions. Add a configuration option only when someone is likely to change it between runs.
* Define functions with keyword-only arguments. Ruff enforces this.
* Let `main.py` connect the pipeline stages. Load the model and calibration data once and pass them to the stages that need them.
* Keep model details in one place so the same pipeline can convert different architectures. Train only what stock vLLM can serve.

## Calibration and evaluation

* Keep benchmark questions and overlapping datasets out of calibration.
* Assign whole conversations to training, validation and test sets within each task. Then balance token budgets across tasks.
* Replay prompts and outputs together so the model sees the original context. Judge prediction errors on assistant tokens.
* Compare runs on the same test samples. Check which tasks finished before interpreting scores. Token agreement and small benchmark runs are useful diagnostics, but neither proves parity.

## Shared server

* Start with the synced logs in `logs/`. Check which commit and settings the run used. A running job keeps the code and settings it started with.
* Keep SSH sessions read only unless the user explicitly requests changes. Never print `.env`. It contains credentials.
* Writes to the network share can stall for minutes. Stream intermediate data or keep it in CPU memory. Check free space before using local disk. Avoid RAM disks.
* Batch small writes to the share. If the GPU is idle during a stall, check whether the process is waiting on a network write. Never force an unmount on a shared server.
* Plan for the longest conversation. Keep one model on the GPU. Run replay and evaluation without gradients. Reuse the KV cache across chunks and reset it for each conversation.

## Checks

* Run `.venv/bin/ruff check src` and `.venv/bin/ruff format --check src`.
* Run Python with `nix develop -c .venv/bin/python`. For numerical changes, use a temporary script to compare a tiny random CPU model against a direct calculation.
* Keep local commands short. Do not run training, clustering or the full pipeline locally, even on a tiny model. Do not wait on jobs with long sleeps. Ask the user before starting anything that takes more than a minute.
* State what remains untested on the H100. Distinguish measured time and memory use from estimates.

## Working with the user

* Answer questions and analysis requests without editing code. End analyses with a short table of improvements ranked by impact.
* Explain how each speedup could affect quality. Flag any reduction in tokens, context length or training epochs.
* Write short, plain sentences. Avoid semicolons, dashes and arrows in prose.
