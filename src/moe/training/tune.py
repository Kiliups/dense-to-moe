from collections.abc import Callable
from functools import partial
from itertools import batched
from statistics import fmean

import torch
from transformers import PreTrainedModel

from moe.shared import Adapter, calibration_samples, feed
from moe.training.distill import distill
from moe.training.layer import LayerTrainer
from moe.training.router import RouterTrainer
from shared import MoeConfig
from utils.log import logger

BLOCK_LAYERS = 16


def tune(
    *,
    model: PreTrainedModel,
    assignments: list[torch.Tensor],
    config: MoeConfig,
    measure: Callable[..., None],
    block_layers: int = BLOCK_LAYERS,
) -> list[Adapter]:
    """Learn the perfect router's choices, correct the hidden states block by block, then
    distill the dense model's logits end to end, measuring the adapters after each step."""
    if block_layers <= 0:
        raise ValueError("block_layers must be positive")
    model.requires_grad_(requires_grad=False)
    samples = calibration_samples(config=config)
    pairs = list(zip(model.model.layers, assignments, strict=True))
    adapters = _tune_routers(model=model, pairs=pairs, samples=samples, config=config)
    measure(step="trained router", adapters=adapters)
    if config.layer_epochs > 0:
        _tune_layers(
            model=model,
            pairs=pairs,
            adapters=adapters,
            samples=samples,
            config=config,
            block_layers=block_layers,
        )
        measure(step="layer correction", adapters=adapters)
    if config.distill_epochs > 0:
        distill(
            model=model,
            assignments=assignments,
            adapters=adapters,
            samples=samples,
            config=config,
        )
        measure(step="distillation", adapters=adapters)
    return adapters


def _tune_routers(
    *,
    model: PreTrainedModel,
    pairs: list[tuple[torch.nn.Module, torch.Tensor]],
    samples: list[tuple[str, list[int]]],
    config: MoeConfig,
) -> list[Adapter]:
    routers = [
        RouterTrainer(layer=layer, assignment=assignment, config=config, samples=samples)
        for layer, assignment in pairs
    ]
    try:
        for epoch in range(1, config.router_epochs + 1):
            for router in routers:
                router.moe_input = epoch > 1
            feed(model=model, samples=samples, description="tuning the router")
            mean = fmean(router.epoch_error() for router in routers)
            logger.info(f"router epoch {epoch}/{config.router_epochs}: router error {mean:.1%}")
    finally:
        for router in routers:
            router.remove()
    return [router.tuned.requires_grad_(requires_grad=False) for router in routers]


def _tune_layers(  # noqa: PLR0913
    *,
    model: PreTrainedModel,
    pairs: list[tuple[torch.nn.Module, torch.Tensor]],
    adapters: list[Adapter],
    samples: list[tuple[str, list[int]]],
    config: MoeConfig,
    block_layers: int,
) -> None:
    """Train layer corrections in sequential blocks with frozen upstream MoE layers."""
    layers: list[LayerTrainer] = []
    modes = [partial(_set_dense, layers=layers, dense=dense) for dense in (True, False)]
    try:
        for block in batched(zip(pairs, adapters, strict=True), block_layers):
            start = len(layers)
            layers.extend(
                LayerTrainer(
                    layer=layer,
                    assignment=assignment,
                    config=config,
                    adapter=adapter,
                    samples=samples,
                )
                for (layer, assignment), adapter in block
            )
            active = layers[start:]
            end = len(layers)
            label = f"correction layers {start}-{end - 1}"
            for epoch in range(1, config.layer_epochs + 1):
                feed(
                    model=model,
                    samples=samples,
                    description=f"tuning {label}",
                    modes=modes,
                    stop_before=pairs[end][0] if end < len(pairs) else None,
                )
                mean = fmean(trainer.epoch_error() for trainer in active)
                logger.info(f"{label} epoch {epoch}/{config.layer_epochs}: layer error {mean:.1%}")
            for trainer in active:
                trainer.freeze()
    finally:
        for trainer in layers:
            trainer.remove()


def _set_dense(*, layers: list[LayerTrainer], dense: bool) -> None:
    for layer in layers:
        layer.dense = dense
