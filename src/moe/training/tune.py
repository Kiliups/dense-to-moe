import json
from bisect import bisect_left
from collections.abc import Callable
from functools import partial
from itertools import accumulate, batched
from statistics import fmean

import torch
from transformers import PreTrainedModel

from moe.error import evaluate
from moe.shared import Adapter, calibration_samples, feed
from moe.shared.layer import RANK
from moe.shared.storage import work_dir
from moe.training.distill import WINDOW, distill
from moe.training.layer import LayerTrainer
from moe.training.router import RouterTrainer
from shared import MoeConfig
from utils.log import logger

BLOCK_LAYERS = 16
ROUTER_TOKENS = 2_000_000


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
    # The samples are shuffled, so the first ones mix every task.
    counts = list(accumulate(len(tokens) for _, tokens in samples))
    routed = samples[: bisect_left(counts, ROUTER_TOKENS) + 1]
    adapters = _tune_routers(model=model, pairs=pairs, samples=routed, config=config)
    measure(step="trained router", adapters=adapters)
    if config.layer_epochs > 0:
        _allocate(
            model=model,
            assignments=assignments,
            config=config,
            adapters=adapters,
            block_layers=block_layers,
        )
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
        size = sum(p.nbytes for adapter in adapters for p in adapter.parameters())
        with work_dir(config=config, destination=config.data, required=size) as work:
            distill(
                model=model,
                assignments=assignments,
                adapters=adapters,
                samples=samples,
                config=config,
                checkpoint_path=work / "best_distillation.pt",
            )
        measure(step="distillation", adapters=adapters)
        _compare_context(model=model, assignments=assignments, config=config, adapters=adapters)
    return adapters


def _allocate(
    *,
    model: PreTrainedModel,
    assignments: list[torch.Tensor],
    config: MoeConfig,
    adapters: list[Adapter],
    block_layers: int,
) -> None:
    """Rank blocks by validation agreement recovered per restored layer at uniform k."""
    validate = partial(
        evaluate,
        model=model,
        assignments=assignments,
        config=config,
        adapters=adapters,
        samples=calibration_samples(config=config, split="validation"),
    )
    baseline = validate()["same"]
    gains = {}
    for start in range(0, len(adapters), block_layers):
        block = range(start, min(start + block_layers, len(adapters)))
        same = validate(restore=block)["same"]
        gains[block] = (same - baseline) / len(block)
        logger.info(
            "dense layers %d-%d: same top %.2f%% (%+.2f pp)",
            start,
            block[-1],
            100 * same,
            100 * (same - baseline),
        )
    # Transfer equal capacity from the least sensitive block to the most sensitive one.
    low, high = min(gains, key=gains.__getitem__), max(gains, key=gains.__getitem__)
    if gains[high] > max(0, gains[low]):
        for donor, recipient in zip(low, high, strict=False):
            adapters[donor].set_rank(rank=RANK - RANK // 4)
            adapters[recipient].set_rank(rank=RANK + RANK // 4)
            # vLLM exports a single global k. Variable k is a training-only experiment.
            if not config.quant_epochs and 1 < config.active_experts < config.experts:
                adapters[donor].active = config.active_experts - 1
                adapters[recipient].active = config.active_experts + 1
        if any(a.active for a in adapters):
            candidate = validate()["same"]
            logger.info(
                "variable k validation same top %.2f%% vs %.2f%%", 100 * candidate, 100 * baseline
            )
            if candidate <= baseline:
                for adapter in adapters:
                    adapter.active = None
    allocation = {
        "baseline": baseline,
        "gain_per_layer": {f"{b.start}-{b[-1]}": gain for b, gain in gains.items()},
        "active_experts": [a.active or config.active_experts for a in adapters],
        "rank": [a.down.out_features for a in adapters],
    }
    (config.log / "sensitivity.json").write_text(json.dumps(allocation, indent=2))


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


def _compare_context(
    *,
    model: PreTrainedModel,
    assignments: list[torch.Tensor],
    config: MoeConfig,
    adapters: list[Adapter],
) -> None:
    """Compare cache resets on exactly the same positions from train and test."""
    compare = partial(
        evaluate, model=model, assignments=assignments, config=config, adapters=adapters
    )
    results = {}
    for split in ("train", "test"):
        remaining = config.validation_tokens
        samples = []
        for task, tokens in calibration_samples(config=config, split=split):
            samples.append((task, tokens[:remaining]))
            remaining -= len(samples[-1][1])
            if not remaining:
                break
        windows = [
            (task, tokens[i : i + WINDOW])
            for task, tokens in samples
            for i in range(0, len(tokens), WINDOW)
        ]
        for mode, inputs in (("full", samples), ("reset", windows)):
            metrics = compare(samples=inputs)
            results[f"{split}_{mode}"] = metrics
            logger.info(
                "%s %s: %d tokens, KL %.3f, same top %.2f%%",
                split,
                mode,
                metrics["tokens"],
                metrics["kl"],
                metrics["same"] * 100,
            )
    (config.log / "context.json").write_text(json.dumps(results, indent=2))
