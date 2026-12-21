import json
from bisect import bisect_left
from collections.abc import Collection
from contextlib import ExitStack
from functools import partial
from itertools import accumulate, batched
from statistics import fmean

import torch
from accelerate.utils import get_max_memory

from moe.checkpoint import checkpoint, fingerprint, restore
from moe.distill import WINDOW, distill
from moe.evaluate import Evaluator
from moe.layer import EXPERT_RANK, RANK, Adapter, Moe, install_all
from moe.model import Replay, feed
from moe.samples import Sample, Samples
from moe.trainers import CorrectionTrainer, RouterTrainer, optimizer_steps
from shared import MoeConfig
from utils.log import logger

BLOCK_LAYERS = 16
ROUTER_TOKENS = 2_000_000


def tune(
    *, moe: Moe, samples: Samples, evaluator: Evaluator, resume: bool = False
) -> list[Adapter]:
    config = moe.config
    moe.model.requires_grad_(requires_grad=False)
    key = fingerprint(moe=moe, samples=samples)
    adapters = restore(evaluator=evaluator, key=key) if resume else None
    if adapters is None:
        evaluator.measure(step="perfect router")
        router_samples = _first_samples(
            samples=samples.train, tokens=min(ROUTER_TOKENS, config.calibration_tokens)
        )
        adapters = _train_routers(moe=moe, samples=router_samples)
        evaluator.measure(step="trained router", adapters=adapters)
        checkpoint(evaluator=evaluator, adapters=adapters, key=key)
    if config.layer_epochs > 0 and "layer correction" not in evaluator.steps:
        _shift_capacity(
            adapters=adapters, samples=samples.validation, evaluator=evaluator, config=config
        )
        _train_corrections(moe=moe, adapters=adapters, samples=samples.train)
        evaluator.measure(step="layer correction", adapters=adapters)
        checkpoint(evaluator=evaluator, adapters=adapters, key=key)
    if config.distill_epochs > 0 and "distillation" not in evaluator.steps:
        distill(moe=moe, adapters=adapters, samples=samples, evaluator=evaluator)
        evaluator.measure(step="distillation", adapters=adapters)
        _compare_context(adapters=adapters, samples=samples, evaluator=evaluator, config=config)
        checkpoint(evaluator=evaluator, adapters=adapters, key=key)
    return adapters


def _train_routers(*, moe: Moe, samples: list[Sample]) -> list[Adapter]:
    config = moe.config
    steps = optimizer_steps(epochs=config.router_epochs, lengths=_lengths(samples=samples))
    routers = [RouterTrainer(layer=layer, steps=steps) for layer in moe.layers]
    with install_all(mlps=routers):
        for epoch in range(1, config.router_epochs + 1):
            feed(model=moe.model, samples=samples, description="tuning the router")
            mean = fmean(router.epoch_error() for router in routers)
            logger.info(f"router epoch {epoch}/{config.router_epochs}: router error {mean:.1%}")
    return [router.best_adapter() for router in routers]


def _shift_capacity(
    *, adapters: list[Adapter], samples: list[Sample], evaluator: Evaluator, config: MoeConfig
) -> None:
    def same_top(*, restore: Collection[int] = ()) -> float:
        metrics = evaluator.logit_error(adapters=adapters, samples=samples, restore=restore)
        return metrics["assistant"]["same"]

    baseline = same_top()
    gains = {}
    for block in batched(range(len(adapters)), BLOCK_LAYERS):
        restored = same_top(restore=block)
        gains[block] = (restored - baseline) / len(block)
        logger.info(
            "dense layers %d-%d: assistant same top %.2f%% (%+.2f pp)",
            block[0],
            block[-1],
            100 * restored,
            100 * (restored - baseline),
        )
    low, high = min(gains, key=gains.__getitem__), max(gains, key=gains.__getitem__)
    variable_k = not config.quantize and 1 < config.active_experts < config.experts
    if gains[high] > max(0, gains[low]):
        for donor, recipient in zip(low, high, strict=False):
            adapters[donor].set_rank(rank=RANK - RANK // 4)
            adapters[recipient].set_rank(rank=2 * RANK, expert_rank=2 * EXPERT_RANK)
            if variable_k:
                adapters[donor].active = config.active_experts - 1
                adapters[recipient].active = config.active_experts + 1
        if variable_k:
            candidate = same_top()
            logger.info(
                "variable k validation assistant same top %.2f%% vs %.2f%%",
                100 * candidate,
                100 * baseline,
            )
            if candidate <= baseline:
                for adapter in adapters:
                    adapter.active = None
    allocation = {
        "baseline": baseline,
        "gain_per_layer": {f"{block[0]}-{block[-1]}": gain for block, gain in gains.items()},
        "active_experts": [adapter.active or config.active_experts for adapter in adapters],
        "rank": [adapter.down.out_features for adapter in adapters],
        "expert_rank": [adapter.experts_in.out_features for adapter in adapters],
    }
    (config.log / "sensitivity.json").write_text(json.dumps(allocation, indent=2))


def _correction_cache(*, moe: Moe, tokens: int) -> torch.Tensor | None:
    model = moe.model.model
    hidden = model.embed_tokens.weight
    size = 2 * tokens * hidden.shape[1] * hidden.element_size()
    if len(model.layers) <= BLOCK_LAYERS:
        return None
    if size > get_max_memory().get("cpu", 0) // 2:
        logger.warning("Not enough free host RAM for correction inputs. Replaying frozen layers.")
        return None
    # Each block reuses the first block's mask layout and local KV cache indices.
    types = model.config.layer_types
    if any(kind != types[i % BLOCK_LAYERS] for i, kind in enumerate(types)):
        return None
    logger.info("caching correction inputs in %.1f GiB of host RAM", size / 2**30)
    return torch.empty((2, tokens, hidden.shape[1]), dtype=hidden.dtype, device="cpu")


def _train_corrections(*, moe: Moe, adapters: list[Adapter], samples: list[Sample]) -> None:
    config, layers = moe.config, moe.layers
    lengths = _lengths(samples=samples)
    steps = optimizer_steps(epochs=config.layer_epochs, lengths=lengths)
    states = _correction_cache(moe=moe, tokens=sum(lengths))
    trainers: list[CorrectionTrainer] = []
    backbone = moe.model.model
    decoders = backbone.layers
    with ExitStack() as stack:
        # Keep the raw residual stream at block boundaries. KV indices are local to the slice.
        stack.callback(setattr, backbone, "layers", decoders)
        stack.callback(setattr, backbone, "norm", backbone.norm)
        backbone.norm = torch.nn.Identity()
        for block in batched(range(len(layers)), BLOCK_LAYERS):
            active = [
                CorrectionTrainer(layer=layers[index], adapter=adapters[index], steps=steps)
                for index in block
            ]
            stack.enter_context(install_all(mlps=active))
            trainers += active
            after = block[-1] + 1
            start = block[0] if states is not None else 0
            backbone.layers = decoders[start:after]
            dense = Replay(prepare=partial(_set_dense, trainers=trainers, dense=True))
            routed = Replay(prepare=partial(_set_dense, trainers=trainers, dense=False))
            if states is not None and start:
                dense.inputs, routed.inputs = states
                for index, decoder in enumerate(backbone.layers):
                    attention = getattr(decoder, "linear_attn", None) or decoder.self_attn
                    stack.callback(setattr, attention, "layer_idx", attention.layer_idx)
                    attention.layer_idx = index
            label = f"correction layers {block[0]}-{block[-1]}"
            replay = partial(feed, model=moe.model, samples=samples)
            for epoch in range(1, config.layer_epochs + 1):
                if states is not None and after < len(layers) and epoch == config.layer_epochs:
                    dense.outputs = states[0]
                replay(description=f"tuning {label}", streams=[dense, routed])
                mean = fmean(trainer.epoch_error() for trainer in active)
                logger.info(f"{label} epoch {epoch}/{config.layer_epochs}: layer error {mean:.1%}")
            for trainer in active:
                trainer.freeze()
            # Training outputs used changing weights. Replay once with the final adapters.
            if states is not None and after < len(layers):
                routed.outputs = states[1]
                replay(description=f"replaying {label}", streams=[routed])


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
            (task, tokens[start : start + WINDOW], written[start : start + WINDOW])
            for task, tokens, written in full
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
    return [len(tokens) for _, tokens, _ in samples]


def _first_samples(*, samples: list[Sample], tokens: int) -> list[Sample]:
    counts = list(accumulate(_lengths(samples=samples)))
    return samples[: bisect_left(counts, tokens) + 1]


def _first_tokens(*, samples: list[Sample], tokens: int) -> list[Sample]:
    taken = []
    for task, sample, written in samples:
        taken.append((task, sample[:tokens], written[:tokens]))
        tokens -= len(taken[-1][1])
        if not tokens:
            break
    return taken
