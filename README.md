# dense-to-moe

Converts a dense LLM into a mixture of experts (MoE) that runs on vLLM. It splits every MLP of [Qwen3.8 27B](https://huggingface.co/Qwen/Qwen3.8-27B) into routed experts and a shared expert, then trains the MoE to behave like the dense model. The goal is an MoE that scores as well as the dense INT4 model on the benchmarks while running fewer parameters per token.

## Pipeline

`make moe` runs these steps.

1. **Calibration.** vLLM serves the dense model while [Inspect](https://inspect.aisi.org.uk) runs SWE-rebench (July 2026), FACET Terminal and OpenScience on it. The token ids become the training data. The samples cover the start, middle and end of the conversations.
2. **Experts.** Balanced k-means groups each layer's neurons by their activations into 64 experts of 192 neurons. The other 5120 neurons form the shared expert. They are the ones with the largest squared contribution to the MLP output, summed over all tokens. A perfect router then picks the best 4 experts for each token of held out conversations. The console shows the error of each layer, which is the length of the difference between the dense and the MoE MLP output divided by the length of the dense one, averaged over the tokens. It also shows the KL from the dense model and how much the cross entropy rises, for all tokens and for the assistant's tokens alone.
3. **Tuning.** Routers learn to pick 4 experts per token. Low-rank corrections recover each layer's dense output, with more rank for the most sensitive layers. Distillation then trains the whole MoE against the dense logits.
4. **MTP.** The multi-token prediction head becomes an MoE too, so vLLM can still draft tokens with it.
5. **Export.** GPTQ quantizes the weights to INT4 layer by layer and writes a compressed-tensors Qwen3.5 MoE checkpoint for vLLM. The INT4 MoE is then scored against the dense logits.
6. **Quick benchmark.** vLLM serves the export for a small sample of each benchmark, set in `[benchmark_samples]`.

`make benchmark` runs GPQA Diamond, MMMLU, Terminal-Bench 2.1 and DeepSWE 1.1 on a model served by vLLM.

## Setup

You need an NVIDIA A100 or H100, Docker with the NVIDIA runtime and a Hugging Face token.

```sh
cp .env.example .env   # then set HF_TOKEN
```

## Usage

```sh
make moe                         # convert the model
make benchmark                   # benchmark the model in config/benchmark.toml
make run                         # open a shell in the container
make logs h100 /remote/storage   # copy a server's logs to ./logs
make clean                       # remove the project's containers and images
```

The correction cache uses up to half of available host RAM.

Settings live in `config/moe.toml` and `config/benchmark.toml`. Tables like `[h100]` override them per GPU. To benchmark a converted model, set `model = "h100/<run>"` in `config/benchmark.toml`.

## Output

Each run writes to `logs/moe/<gpu>/<run>` or `logs/benchmark/<gpu>/<run>` in the storage directory. You find the console and vLLM output there, the Inspect logs, the scores in `results.json` and the logit error after each conversion step in `moe.json`, for all tokens and for the assistant's tokens alone. The exported checkpoint goes to `data/moe/<gpu>/<run>/model`.

## Development

```sh
nix develop
uv sync --extra sm80
uv run ruff check src
uv run ruff format src
```
