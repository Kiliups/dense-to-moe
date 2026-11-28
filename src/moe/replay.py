import gc
import sys
from collections.abc import Iterator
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

# Tokens per forward pass through the cache, so a long call's activations fit in memory.
FORWARD_TOKENS = 4096
# Tokens run through the model at most, split equally over the tasks.
REPLAY_TOKENS = 1_000_000


def load_model(*, config: MoeConfig) -> PreTrainedModel:
    gc.collect()  # accelerate's hooks keep a previous model alive in reference cycles
    # The KV cache grows with every call, which fragments the default allocator into OOMs.
    torch.cuda.memory._set_allocator_settings("expandable_segments:True")  # noqa: SLF001
    model_config = AutoConfig.from_pretrained(config.model)
    quantization = model_config.quantization_config
    quantization["ignore"] = [
        name.replace("model.language_model.", "model.") for name in quantization["ignore"]
    ]
    return AutoModelForCausalLM.from_pretrained(
        config.model,
        config=model_config,
        dtype=torch.bfloat16,
        device_map="auto",
        quantization_config=CompressedTensorsConfig(dequantize=True),
    )


def replay(*, config: MoeConfig) -> list[torch.Tensor]:
    """Return per layer the samples x neurons matrix of mean gate activations."""
    model = load_model(config=config)
    layers = [_Layer(mlp=layer.mlp) for layer in model.model.layers]
    feed(model=model, config=config, layers=layers)
    return [layer.profiles() for layer in layers]


def feed(*, model: PreTrainedModel, config: MoeConfig, layers: list[Any]) -> dict[str, int]:
    """Run every calibration sample through the model and return the tokens per task."""
    tokens_per_task: dict[str, int] = {}
    # The progress bar goes to the terminal only, not into console.log.
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    bar = progress.add_task("replaying", total=REPLAY_TOKENS)
    with torch.inference_mode(), progress:
        for task, tokens in _samples(log_dir=max(config.log.parent.glob("*/inspect"))):
            for layer in layers:
                layer.task = task
            cache = DynamicCache(config=model.config)
            for offset in range(0, len(tokens), FORWARD_TOKENS):
                model(
                    input_ids=torch.tensor(
                        [tokens[offset : offset + FORWARD_TOKENS]], device=model.device
                    ),
                    past_key_values=cache,
                    logits_to_keep=1,
                )
            tokens_per_task[task] = tokens_per_task.get(task, 0) + len(tokens)
            progress.update(bar, description=f"replaying {task}", advance=len(tokens))
    return tokens_per_task


class _Layer:
    """Collects each neuron's mean gate activation Swish(x W_gate) per sample, as ExpertWeaver."""

    def __init__(self, *, mlp: torch.nn.Module) -> None:
        self._neurons = mlp.down_proj.in_features
        self._sums: list[torch.Tensor] = []
        self._tokens: list[int] = []
        mlp.act_fn.register_forward_hook(self._collect)

    def _start(self, _: str) -> None:
        """Feed sets the task before every sample, which starts the sample's profile."""
        self._sums.append(torch.zeros(self._neurons))
        self._tokens.append(0)

    task = property(fset=_start)

    def _collect(self, _: torch.nn.Module, __: tuple[torch.Tensor], gates: torch.Tensor) -> None:  # noqa: PLR0917
        self._sums[-1] += gates[0].sum(dim=0, dtype=torch.float32).cpu()
        self._tokens[-1] += gates.shape[1]

    def profiles(self) -> torch.Tensor:
        return torch.stack(self._sums) / torch.tensor(self._tokens)[:, None]


def _samples(*, log_dir: Path) -> Iterator[tuple[str, list[int]]]:
    """Yield the tokens of every sample's last model call, which holds the whole conversation."""
    logs = list_eval_logs(str(log_dir))
    for log in logs:
        share = REPLAY_TOKENS // len(logs)
        for sample in read_eval_log_samples(log, all_samples_required=False):
            calls = [
                event.call
                for event in sample.events
                if isinstance(event, ModelEvent) and event.call and not event.error
            ]
            if calls:
                response = cast("dict[str, Any]", calls[-1].response)
                tokens = response["prompt_token_ids"] + response["choices"][0]["token_ids"]
                tokens = tokens[:share]
                share -= len(tokens)
                yield log.task, tokens
            if not share:
                break
