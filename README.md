# dense-to-moe

Converts a dense LLM into a mixture of experts (MoE) that runs on vLLM. It splits every MLP of [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B) into routed experts and a shared expert, then trains the MoE to behave like the dense model. The goal is an MoE that scores as well as the dense INT4 model on the benchmarks while running fewer parameters per token.

## Pipeline

`make moe` runs these steps.

1. **Calibration.** vLLM serves the dense model while [Inspect](https://inspect.aisi.org.uk) runs SWE-rebench (July 2026), FACET Terminal and OpenScience on it. The token ids become the training data. The samples cover the start, middle and end of the conversations.
2. **Experts.** Each layer groups neurons with similar contributions into 240 experts of 64 neurons. Positions that predict an assistant token count `assistant_weight` times as much as the others, here and in router training. The 2048 neurons whose contributions are on average largest relative to the MLP output form the shared expert. Averaging sizes instead of squares favors neurons that matter on many tokens over those with a few peaks. About half of the model's parameters are active per token. The perfect router sets a baseline on held out conversations by greedily selecting 32 experts per token. The same router on randomly regrouped neurons shows how much the grouping helps. A slow search over single neurons estimates the ceiling. It picks any 4096 neurons per token, as many as the MoE uses. It starts with the largest contributions and passes over all neurons 8 times, swapping a few at a time. It stops slightly above the best error that single swaps reach, and can miss the optimum.
3. **Tuning.** Routers pick 32 experts per token. A straight through estimator lets all 240 scores learn from the dense MLP reconstruction error. The routers of the epoch with the lowest validation error are kept, with tokens weighted as in training. With `joint_routers = true` in `config/moe.toml`, router training also swaps neurons between experts, including the shared one, when that lowers the layer error. The swaps stop for the last `assignment_freeze_fraction` of the training steps. The pipeline saves the routers and their experts in `routers.pt` and compares them with the two perfect routers on the same conversations and cached dense outputs. If neurons moved, it also measures the perfect router on the final experts. Distillation then trains the saved routers and a LoRA on every MLP weight on the KL divergence to the dense logits and the cross-entropy on the tokens the assistant wrote, weighted by `kl_weight` and `ce_weight`. The MoE reads whole conversations, but only assistant tokens count in the loss. The weights of the epoch with the lowest validation KL are saved in `data/moe/<gpu>/<run>/distilled.pt`.
4. **MTP.** Qwen's multi-token prediction head becomes an MoE too, so vLLM can still draft tokens with it. Its neurons are clustered like the others. A router and a LoRA then train on the KL divergence to the MoE's own next prediction. Muse Glimmer uses a separate draft model, which stays as it is.
5. **INT4 and export.** [LLM Compressor](https://github.com/vllm-project/llm-compressor) quantizes the merged weights with GPTQ on the validation conversations. The error table then scores the INT4 MoE, and the pipeline writes it as a compressed-tensors MoE checkpoint for vLLM. vLLM has no Muse Glimmer MoE, so serve that checkpoint with `python -m muse_moe serve` instead of `vllm serve`.
6. **Quick benchmark.** vLLM serves the export for a small sample of each benchmark, set in `[benchmark_samples]`.

`make benchmark` runs GPQA Diamond, MMMLU, Terminal-Bench 2.1 and DeepSWE 1.1 on a model served by vLLM.

## Setup

You need an NVIDIA A100 or H100, Docker with the NVIDIA runtime and a Hugging Face token.

```sh
cp .env.example .env   # then set HF_TOKEN
```

## Usage

```sh
make moe                             # convert the model
make moe ARGS="--resume calibration" # reuse the latest calibration
make moe ARGS="--resume experts"     # also reuse its experts
make moe ARGS="--resume routers"     # also reuse its routers
make moe ARGS="--resume export"      # only benchmark the latest exported model
make benchmark                       # benchmark the model in config/benchmark.toml
make run                             # open a shell in the container
make logs h100 /remote/storage       # copy a server's logs to ./logs
make clean                           # remove the project's containers and images
```

A resumed run hard links the results of the same model's latest run that has them into its own log directory, so they take no extra space. It does not check whether the settings or the code changed. After such a change, resume from the last stage that it does not affect.

Settings live in `config/moe.toml` and `config/benchmark.toml`. Tables like `[h100]` override them per GPU. To convert another model, set `model` in `config/moe.toml` to the name of one of its `[models]` sections. To benchmark a converted model, set `model = "h100/<run>"` in `config/benchmark.toml`.

## Output

Each run writes to `logs/<model>/moe/<gpu>/<run>` or `logs/<model>/benchmark/<gpu>/<run>` in the storage directory. You find the console and vLLM output there, the Inspect logs, the scores in `results.json` and the logit error after each conversion step in `moe.json`, for assistant tokens and other tokens separately. The exported checkpoint goes to `data/moe/<gpu>/<run>/model`.

## Development

```sh
nix develop
uv sync --extra sm80
uv run ruff check src
uv run ruff format src
```
