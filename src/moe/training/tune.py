from collections.abc import Callable, Sequence
from functools import partial

import torch
from transformers import PreTrainedModel

from moe.shared import Adapter, calibration_samples, feed, load_model
from moe.training.layer import LayerTrainer
from moe.training.router import RouterTrainer
from shared import MoeConfig
from utils.log import logger


def tune(*, assignments: list[torch.Tensor], config: MoeConfig) -> list[Adapter]:
    """Distill per layer the dense MLP into its experts, in passes of the dense model over the
    calibration tokens: first the router learns the perfect router's experts, then the correction
    what the MoE layers miss of the dense hidden state."""
    model = load_model(config=config)
    model.requires_grad_(requires_grad=False)
    samples = calibration_samples(config=config)
    pairs = list(zip(model.model.layers, assignments, strict=True))
    routers = [
        RouterTrainer(layer=layer, assignment=assignment, config=config, samples=samples)
        for layer, assignment in pairs
    ]
    _stage(
        model=model,
        samples=samples,
        trainers=routers,
        modes=[lambda: None],
        epochs=config.router_epochs,
        stage="router",
        error="router error",
    )
    adapters = [router.tuned for router in routers]
    layers = [
        LayerTrainer(
            layer=layer, assignment=assignment, config=config, adapter=adapter, samples=samples
        )
        for (layer, assignment), adapter in zip(pairs, adapters, strict=True)
    ]
    _stage(
        model=model,
        samples=samples,
        trainers=layers,
        modes=[partial(_set_dense, layers=layers, dense=dense) for dense in (True, False)],
        epochs=config.layer_epochs,
        stage="correction",
        error="layer error",
    )
    return adapters


def _stage(  # noqa: PLR0913
    *,
    model: PreTrainedModel,
    samples: list[tuple[str, list[int]]],
    trainers: Sequence[RouterTrainer | LayerTrainer],
    modes: Sequence[Callable[[], None]],
    epochs: int,
    stage: str,
    error: str,
) -> None:
    """Train during the epochs' passes over the samples, then remove the trainers' hooks."""
    for epoch in range(1, epochs + 1):
        feed(model=model, samples=samples, description=f"tuning the {stage}", modes=modes)
        mean = sum(trainer.epoch_error() for trainer in trainers) / len(trainers)
        logger.info(f"{stage} epoch {epoch}/{epochs}: {error} {mean:.1%}")
    for trainer in trainers:
        trainer.remove()


def _set_dense(*, layers: list[LayerTrainer], dense: bool) -> None:
    for layer in layers:
        layer.dense = dense
