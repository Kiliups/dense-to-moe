import json
from bisect import bisect_left
from collections.abc import Collection
from contextlib import ExitStack
from functools import partial
from itertools import accumulate, batched
from statistics import fmean

from moe.distill import WINDOW, distill
from moe.evaluate import Evaluator
from moe.layer import RANK, Adapter, Moe, installed
from moe.model import feed
from moe.samples import Sample, Samples
from moe.trainers import CorrectionTrainer, RouterTrainer, optimizer_steps
from shared import MoeConfig
from utils.log import logger

BLOCK_LAYERS = 16
ROUTER_TOKENS = 2_000_000


def tune(*, moe: Moe, samples: Samples, evaluator: Evaluator) -> list[Adapter]:
    config = moe.config
    moe.model.requires_grad_(requires_grad=False)
    router_samples = _first_samples(samples=samples.train, tokens=ROUTER_TOKENS)
    adapters = _train_routers(moe=moe, samples=router_samples)
    evaluator.measure(step="trained router", adapters=adapters)
    if config.layer_epochs > 0:
        _shift_capacity(
            adapters=adapters, samples=samples.validation, evaluator=evaluator, config=config
        )
        _train_corrections(moe=moe, adapters=adapters, samples=samples.train)
        evaluator.measure(step="layer correction", adapters=adapters)
    if config.distill_epochs > 0:
        distill(moe=moe, adapters=adapters, samples=samples, evaluator=evaluator)
        evaluator.measure(step="distillation", adapters=adapters)
        _compare_context(adapters=adapters, samples=samples, evaluator=evaluator, config=config)
    return adapters


def _train_routers(*, moe: Moe, samples: list[Sample]) -> list[Adapter]:
    config = moe.config
    steps = optimizer_steps(epochs=config.router_epochs, lengths=_lengths(samples=samples))
    with installed(
        mlps=(
            RouterTrainer(layer=layer, assignment=assignment, config=config, steps=steps)
            for layer, assignment in zip(moe.layers, moe.assignments, strict=True)
        )
    ) as routers:
        for epoch in range(1, config.router_epochs + 1):
            feed(model=moe.model, samples=samples, description="tuning the router")
            mean = fmean(router.epoch_error() for router in routers)
            logger.info(f"router epoch {epoch}/{config.router_epochs}: router error {mean:.1%}")
    return [router.tuned.requires_grad_(requires_grad=False) for router in routers]


def _shift_capacity(
    *, adapters: list[Adapter], samples: list[Sample], evaluator: Evaluator, config: MoeConfig
) -> None:
    def same_top(*, restore: Collection[int] = ()) -> float:
        metrics = evaluator.logit_error(adapters=adapters, samples=samples, restore=restore)
        return metrics["same"]

    baseline = same_top()
    gains = {}
    for block in batched(range(len(adapters)), BLOCK_LAYERS):
        restored = same_top(restore=block)
        gains[block] = (restored - baseline) / len(block)
        logger.info(
            "dense layers %d-%d: same top %.2f%% (%+.2f pp)",
            block[0],
            block[-1],
            100 * restored,
            100 * (restored - baseline),
        )
    low, high = min(gains, key=gains.__getitem__), max(gains, key=gains.__getitem__)
    variable_k = not config.quant_epochs and 1 < config.active_experts < config.experts
    if gains[high] > max(0, gains[low]):
        for donor, recipient in zip(low, high, strict=False):
            adapters[donor].set_rank(rank=RANK - RANK // 4)
            adapters[recipient].set_rank(rank=RANK + RANK // 4)
            if variable_k:
                adapters[donor].active = config.active_experts - 1
                adapters[recipient].active = config.active_experts + 1
        if any(adapter.active for adapter in adapters):
            candidate = same_top()
            logger.info(
                "variable k validation same top %.2f%% vs %.2f%%", 100 * candidate, 100 * baseline
            )
            if candidate <= baseline:
                for adapter in adapters:
                    adapter.active = None
    allocation = {
        "baseline": baseline,
        "gain_per_layer": {f"{block[0]}-{block[-1]}": gain for block, gain in gains.items()},
        "active_experts": [adapter.active or config.active_experts for adapter in adapters],
        "rank": [adapter.down.out_features for adapter in adapters],
    }
    (config.log / "sensitivity.json").write_text(json.dumps(allocation, indent=2))


def _train_corrections(*, moe: Moe, adapters: list[Adapter], samples: list[Sample]) -> None:
    config, layers = moe.config, moe.layers
    steps = optimizer_steps(epochs=config.layer_epochs, lengths=_lengths(samples=samples))
    trainers: list[CorrectionTrainer] = []
    modes = [partial(_set_dense, trainers=trainers, dense=dense) for dense in (True, False)]
    with ExitStack() as stack:
        for block in batched(range(len(layers)), BLOCK_LAYERS):
            active = [
                stack.enter_context(
                    CorrectionTrainer(
                        layer=layers[index],
                        assignment=moe.assignments[index],
                        config=config,
                        adapter=adapters[index],
                        steps=steps,
                    )
                )
                for index in block
            ]
            trainers += active
            after = block[-1] + 1
            label = f"correction layers {block[0]}-{block[-1]}"
            for epoch in range(1, config.layer_epochs + 1):
                feed(
                    model=moe.model,
                    samples=samples,
                    description=f"tuning {label}",
                    modes=modes,
                    stop_before=layers[after] if after < len(layers) else None,
                )
                mean = fmean(trainer.epoch_error() for trainer in active)
                logger.info(f"{label} epoch {epoch}/{config.layer_epochs}: layer error {mean:.1%}")
            for trainer in active:
                trainer.freeze()


def _set_dense(*, trainers: list[CorrectionTrainer], dense: bool) -> None:
    for trainer in trainers:
        trainer.dense = dense


def _compare_context(
    *, adapters: list[Adapter], samples: Samples, evaluator: Evaluator, config: MoeConfig
) -> None:
    results = {}
    for split, pool in (("train", samples.train), ("test", samples.test)):
        full = _first_tokens(samples=pool, tokens=config.validation_tokens)
        reset = [
            (task, tokens[start : start + WINDOW])
            for task, tokens in full
            for start in range(0, len(tokens), WINDOW)
        ]
        for mode, inputs in (("full", full), ("reset", reset)):
            metrics = evaluator.logit_error(adapters=adapters, samples=inputs)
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


def _lengths(*, samples: list[Sample]) -> list[int]:
    return [len(tokens) for _, tokens in samples]


def _first_samples(*, samples: list[Sample], tokens: int) -> list[Sample]:
    counts = list(accumulate(_lengths(samples=samples)))
    return samples[: bisect_left(counts, tokens) + 1]


def _first_tokens(*, samples: list[Sample], tokens: int) -> list[Sample]:
    taken = []
    for task, sample in samples:
        taken.append((task, sample[:tokens]))
        tokens -= len(taken[-1][1])
        if not tokens:
            break
    return taken
