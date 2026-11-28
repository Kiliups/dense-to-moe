import gc
import sys
from collections.abc import Iterator
from dataclasses import dataclass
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

FORWARD_TOKENS = 4096
# New tokens replayed at most, split equally over the tasks.
REPLAY_TOKENS = 1_000_000


@dataclass(kw_only=True)
class Graph:
    shared: torch.Tensor
    correlation: torch.Tensor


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


def replay(*, config: MoeConfig) -> list[Graph]:
    """Return per layer the shared neurons and the correlation graph of the routed ones."""
    model = load_model(config=config)
    layers = [_Layer(down_proj=layer.mlp.down_proj) for layer in model.model.layers]
    feed(model=model, config=config, layers=layers)
    return [layer.graph(routed_count=config.experts * config.expert_width) for layer in layers]


def feed(*, model: PreTrainedModel, config: MoeConfig, layers: list[Any]) -> dict[str, int]:
    """Run every calibration model call through the model and return the new tokens per task."""
    tokens_per_task: dict[str, int] = {}
    # The progress bar goes to the terminal only, not into console.log.
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    bar = progress.add_task("replaying", total=REPLAY_TOKENS)
    with torch.inference_mode(), progress:
        cache, cached = DynamicCache(config=model.config), 0
        for task, tokens, start in _model_calls(log_dir=config.log / "inspect"):
            # A call that extends the previous one continues its cache, any other starts over.
            if start != cached:
                cache, cached = DynamicCache(config=model.config), 0
            for offset in range(cached, len(tokens), FORWARD_TOKENS):
                for layer in layers:
                    layer.task, layer.start = task, max(start - offset, 0)
                model(
                    input_ids=torch.tensor(
                        [tokens[offset : offset + FORWARD_TOKENS]], device=model.device
                    ),
                    past_key_values=cache,
                    logits_to_keep=1,
                )
            cached = len(tokens)
            tokens_per_task[task] = tokens_per_task.get(task, 0) + len(tokens) - start
            progress.update(bar, description=f"replaying {task}", advance=len(tokens) - start)
    return tokens_per_task


class _Layer:
    """Collects how much each MLP neuron contributes to the layer output."""

    def __init__(self, *, down_proj: torch.nn.Linear) -> None:
        neurons = down_proj.in_features
        self._weight_norms = down_proj.weight.float().norm(dim=0)
        self._tokens = 0
        self._sums = torch.zeros(neurons)
        self._products = torch.zeros(neurons, neurons)
        self._active = torch.zeros(neurons, dtype=torch.int64)
        self.task = ""
        self.start = 0  # tokens before it were already seen in an earlier call
        down_proj.register_forward_pre_hook(self._collect)

    def _collect(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        contributions = inputs[0][0, self.start :].float().abs() * self._weight_norms
        if not len(contributions):
            return
        self._tokens += len(contributions)
        self._sums += contributions.sum(dim=0).cpu()
        self._products += (contributions.T @ contributions).cpu()
        self._active += (contributions > contributions.mean(dim=1, keepdim=True)).sum(dim=0).cpu()

    def graph(self, *, routed_count: int) -> Graph:
        shared_count = len(self._active) - routed_count
        by_activity = self._active.argsort(descending=True)
        shared = by_activity[:shared_count].sort().values
        routed = by_activity[shared_count:].sort().values
        mean = self._sums[routed].double() / self._tokens
        products = self._products[routed[:, None], routed].double()
        covariance = products / self._tokens - mean.outer(mean)
        std = covariance.diagonal().sqrt()
        correlation = (covariance / std.outer(std)).nan_to_num().clamp(min=0).float()
        return Graph(shared=shared, correlation=correlation)


def _model_calls(*, log_dir: Path) -> Iterator[tuple[str, list[int], int]]:
    """Yield the tokens of every model call and where its new tokens start."""
    logs = list_eval_logs(str(log_dir))
    for log in logs:
        share = REPLAY_TOKENS // len(logs)
        for sample in read_eval_log_samples(log, all_samples_required=False):
            previous: list[int] = []
            for event in sample.events:
                if share > 0 and isinstance(event, ModelEvent) and event.call and not event.error:
                    response = cast("dict[str, Any]", event.call.response)
                    tokens = response["prompt_token_ids"] + response["choices"][0]["token_ids"]
                    start = _shared_prefix(first=previous, second=tokens)
                    tokens = tokens[: start + share]
                    share -= len(tokens) - start
                    yield log.task, tokens, start
                    previous = tokens
            if share <= 0:
                break


def _shared_prefix(*, first: list[int], second: list[int]) -> int:
    length = 0
    while length < min(len(first), len(second)) and first[length] == second[length]:
        length += 1
    return length
