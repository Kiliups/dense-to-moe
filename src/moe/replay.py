import gc
import math
import random
import sys
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from inspect_ai.event import ModelEvent
from inspect_ai.log import list_eval_logs, read_eval_log_samples
from rich.console import Console
from rich.progress import Progress
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    CompressedTensorsConfig,
    DynamicCache,
    PreTrainedModel,
)

from shared import MoeConfig
from utils import SEED

# Tokens per forward pass through the cache, so a long call's activations fit in memory.
FORWARD_TOKENS = 4096
SHARED_QUANTILE = 0.75  # of a neuron's contributions per token, the highest are shared
# Random ±1 sums of a neuron's contributions per token, whose dot products estimate those of the
# contributions themselves, which would not fit in memory.
SKETCH = 1024


def load_model(*, config: MoeConfig) -> PreTrainedModel:
    gc.collect()  # accelerate's hooks keep a previous model alive in reference cycles
    torch._C._accelerator_setAllocatorSettings("expandable_segments:True")  # noqa: SLF001
    model_config = AutoConfig.from_pretrained(config.model)
    quantization = model_config.quantization_config
    quantization["ignore"] = [
        name.replace("model.language_model.", "model.") for name in quantization["ignore"]
    ]
    # Evenly, since "auto" balances the compressed sizes, not the dequantized ones.
    gpus, layers = torch.cuda.device_count(), model_config.get_text_config().num_hidden_layers
    device_map = {
        "model.embed_tokens": 0,
        **{f"model.layers.{layer}": layer * gpus // layers for layer in range(layers)},
        **dict.fromkeys(("model.norm", "model.rotary_emb", "lm_head"), gpus - 1),
    }
    return AutoModelForCausalLM.from_pretrained(
        config.model,
        config=model_config,
        dtype=torch.bfloat16,
        device_map=device_map,
        quantization_config=CompressedTensorsConfig(dequantize=True),
    )


def replay(*, config: MoeConfig) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return per layer the SKETCH x neurons sketch of the contributions and each neuron's
    SHARED_QUANTILE of its contributions, averaged over the forward passes."""
    model = load_model(config=config)
    layers = [_Layer(mlp=layer.mlp) for layer in model.model.layers]
    feed(model=model, samples=calibration_samples(config=config), description="replaying")
    return [(layer.profiles(), layer.quantiles()) for layer in layers]


def feed(
    *,
    model: PreTrainedModel,
    samples: list[tuple[str, list[int]]],
    description: str,
    modes: Sequence[Callable[[], None]] = (lambda: None,),
) -> None:
    """Run the samples through the model, once per mode, each with its own cache."""
    # The progress bar goes to the terminal only, not into console.log.
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    bar = progress.add_task(description, total=sum(len(tokens) for _, tokens in samples))
    # Not inference mode, whose tensors the tuning's hooks cannot train on.
    with torch.no_grad(), progress:
        for task, tokens in samples:
            caches = [DynamicCache(config=model.config) for _ in modes]
            for offset in range(0, len(tokens), FORWARD_TOKENS):
                for mode, cache in zip(modes, caches, strict=True):
                    mode()
                    model(
                        input_ids=torch.tensor(
                            [tokens[offset : offset + FORWARD_TOKENS]], device=model.device
                        ),
                        past_key_values=cache,
                        logits_to_keep=1,
                    )
            progress.update(bar, description=f"{description} {task}", advance=len(tokens))


class _Layer:
    """Collects a SKETCH of each neuron's contributions |a|·‖w‖ per token and its contribution
    quantile."""

    def __init__(self, *, mlp: torch.nn.Module) -> None:
        down_proj = cast("torch.nn.Linear", mlp.down_proj)
        self._weight_norms = down_proj.weight.float().norm(dim=0)
        self._quantiles = torch.zeros_like(self._weight_norms)
        self._sums = torch.zeros_like(self._weight_norms)
        self._sketch = self._weight_norms.new_zeros(SKETCH, len(self._weight_norms))
        self._signs = self._weight_norms.new_zeros(SKETCH)
        self._generator = torch.Generator(self._weight_norms.device).manual_seed(SEED)
        self._tokens = 0
        down_proj.register_forward_pre_hook(self._contribute)

    def _contribute(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        contributions = inputs[0][0].float().abs() * self._weight_norms
        rank = math.ceil(SHARED_QUANTILE * len(contributions))
        self._quantiles += contributions.kthvalue(rank, dim=0).values * len(contributions)
        self._sums += contributions.sum(dim=0)
        self._tokens += len(contributions)
        bits = torch.randint(
            2,
            (SKETCH, len(contributions)),
            generator=self._generator,
            device=contributions.device,
            dtype=torch.bfloat16,
        )
        signs = bits * 2 - 1
        self._sketch += torch.mm(signs, contributions.bfloat16(), out_dtype=torch.float32)
        self._signs += signs.sum(dim=1, dtype=torch.float32)

    def quantiles(self) -> torch.Tensor:
        return (self._quantiles / self._tokens).cpu()

    def profiles(self) -> torch.Tensor:
        # Minus each neuron's mean, so k-means groups neurons by their tokens, not their size.
        return (self._sketch - self._signs[:, None] * (self._sums / self._tokens)).cpu()


def calibration_samples(
    *, config: MoeConfig, held_out: bool = False
) -> list[tuple[str, list[int]]]:
    samples = list(_samples(config=config))
    tasks = {task for task, _ in samples}
    remaining = {
        True: dict.fromkeys(tasks, config.error_tokens // len(tasks)),
        False: dict.fromkeys(tasks, config.calibration_tokens // len(tasks)),
    }
    chosen = []
    for task, tokens in samples:
        # The held out samples come first, since some tasks have fewer tokens than their share.
        held = remaining[True][task] > 0
        if tokens := tokens[: remaining[held][task]]:
            if held == held_out:
                chosen.append((task, tokens))
            remaining[held][task] -= len(tokens)
    random.Random(SEED).shuffle(chosen)  # noqa: S311
    return chosen


def calibration_log(*, config: MoeConfig) -> Path | None:
    """Return the latest calibration's inspect log dir, of any GPU's runs."""
    runs = config.log.parents[1].glob("*/*/inspect")
    return max(runs, key=lambda inspect: inspect.parent.name, default=None)


def _samples(*, config: MoeConfig) -> Iterator[tuple[str, list[int]]]:
    """Yield the tokens of every sample's last model call, which holds the whole conversation."""
    for log in list_eval_logs(str(calibration_log(config=config))):
        for sample in read_eval_log_samples(log, all_samples_required=False):
            calls = [
                event.call
                for event in sample.events
                if isinstance(event, ModelEvent) and event.call and not event.error
            ]
            if calls:
                response = cast("dict[str, Any]", calls[-1].response)
                yield log.task, response["prompt_token_ids"] + response["choices"][0]["token_ids"]
