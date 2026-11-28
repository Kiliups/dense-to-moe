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

# Tokens per forward pass through the cache, so a long call's activations fit in memory.
FORWARD_TOKENS = 4096
# Tokens run through the model at most, split equally over the tasks.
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
    neurons = model.model.layers[0].mlp.down_proj.in_features
    # Pinned memory lets the GPU copy the products by DMA instead of a single core memcpy.
    staging = torch.empty(neurons, neurons, pin_memory=True)
    routed_count = config.experts * config.expert_width
    kept = neurons - routed_count + config.active_experts * config.expert_width
    layers = [
        _Layer(down_proj=layer.mlp.down_proj, staging=staging, kept=kept)
        for layer in model.model.layers
    ]
    feed(model=model, config=config, layers=layers)
    return [layer.graph(routed_count=routed_count) for layer in layers]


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
    """Collects each MLP neuron's output energy and which neurons are kept for the same tokens."""

    def __init__(self, *, down_proj: torch.nn.Linear, staging: torch.Tensor, kept: int) -> None:
        neurons = down_proj.in_features
        self._staging = staging  # shared by all layers, they run one after another
        self._weight_norms = down_proj.weight.float().norm(dim=0)
        self._kept = kept
        self._tokens = 0
        self._energy = torch.zeros(neurons)
        self._sums = torch.zeros(neurons)
        self._products = torch.zeros(neurons, neurons)
        self.task = ""
        down_proj.register_forward_pre_hook(self._collect)

    def _collect(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        activations = inputs[0][0]
        self._tokens += len(activations)
        contributions = activations.abs() * self._weight_norms
        self._energy += contributions.square().sum(dim=0).cpu()
        # A token keeps the neurons that contribute the most, as many as its MoE keeps, so the
        # correlation of these 0/1 masks groups neurons that are kept for the same tokens.
        top = contributions.topk(self._kept, dim=1).indices
        kept = torch.zeros_like(activations).scatter_(1, top, value=1)
        self._sums += kept.sum(dim=0, dtype=torch.float32).cpu()
        products = torch.mm(kept.T, kept, out_dtype=torch.float32)
        self._products += self._staging.copy_(products)

    def graph(self, *, routed_count: int) -> Graph:
        # The neurons with the most output energy are shared, so every token keeps them.
        shared_count = len(self._energy) - routed_count
        by_energy = self._energy.argsort(descending=True)
        shared = by_energy[:shared_count].sort().values
        routed = by_energy[shared_count:].sort().values
        mean = self._sums[routed].double() / self._tokens
        covariance = self._products[routed[:, None], routed].double().div_(self._tokens)
        del self._products  # the graphs of all layers pile up, so free the products early
        # In place, since every 16384 x 16384 double temporary takes 2 GB.
        covariance.addr_(mean, mean, alpha=-1)
        std = covariance.diagonal().sqrt()
        correlation = covariance.div_(std).div_(std[:, None]).nan_to_num_().clamp_(min=0).float()
        return Graph(shared=shared, correlation=correlation)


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
