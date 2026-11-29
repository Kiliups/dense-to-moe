import math
from typing import cast

import torch

from moe.layer import Adapter, MoeLayer
from moe.replay import FORWARD_TOKENS, calibration_samples, feed, load_model
from shared import MoeConfig
from utils.log import logger

LEARNING_RATE = 1e-3  # per stage, it decays linearly to 0


def tune(*, assignments: list[torch.Tensor], config: MoeConfig) -> list[Adapter]:
    """Distill per layer the dense MLP into its experts, each stage during config.epochs passes of
    the dense model over the calibration tokens: first the router learns the perfect router's
    experts, then the correction what the tuned router's experts miss of the dense output."""
    model = load_model(config=config)
    model.requires_grad_(requires_grad=False)
    samples = calibration_samples(config=config)
    steps = config.epochs * sum(math.ceil(len(tokens) / FORWARD_TOKENS) for _, tokens in samples)
    layers = [
        _LayerTuner(mlp=layer.mlp, assignment=assignment, config=config, steps=steps)
        for layer, assignment in zip(model.model.layers, assignments, strict=True)
    ]
    for stage, error in (("router", "router error"), ("correction", "layer error")):
        for layer in layers:
            layer.start(router=stage == "router")
        for epoch in range(1, config.epochs + 1):
            feed(model=model, samples=samples, description=f"tuning the {stage}")
            mean = sum(layer.epoch_error() for layer in layers) / len(layers)
            logger.info(f"{stage} epoch {epoch}/{config.epochs}: {error} {mean:.1%}")
    return [layer.tuned for layer in layers]


class _LayerTuner(MoeLayer):
    """Takes one optimizer step per forward pass, on the layer's dense input and output, and sums
    the layer error over the epoch."""

    def __init__(
        self, *, mlp: torch.nn.Module, assignment: torch.Tensor, config: MoeConfig, steps: int
    ) -> None:
        super().__init__(mlp=mlp, assignment=assignment, config=config, adapter=None)
        down_proj = self._down_proj
        self.tuned = Adapter(
            hidden=down_proj.out_features, neurons=down_proj.in_features, experts=config.experts
        ).to(down_proj.weight.device)
        gate = cast("torch.nn.Linear", mlp.gate_proj).weight.float()
        routed = self._experts < config.experts
        with torch.no_grad():
            router = self.tuned.router.weight.zero_()
            router.index_add_(0, self._experts[routed], gate[routed]).div_(config.expert_width)
        self.adapter = self.tuned
        self._steps = steps
        self._error = self._norm = torch.zeros((), device=down_proj.weight.device)
        down_proj.register_forward_hook(self._train)

    def start(self, *, router: bool) -> None:
        """Train from now on the router and shared gate, or the correction with them frozen."""
        self._router = router
        tuned = self.tuned.requires_grad_(requires_grad=False)
        trained = [tuned.router, tuned.shared_gate] if router else [tuned.down, tuned.up]
        parameters = [p for module in trained for p in module.requires_grad_().parameters()]
        self._optimizer = torch.optim.AdamW(parameters, lr=LEARNING_RATE)
        self._schedule = torch.optim.lr_scheduler.LinearLR(
            self._optimizer, start_factor=1.0, end_factor=0.0, total_iters=self._steps
        )

    def epoch_error(self) -> float:
        """Return the relative error since the last call, averaged over the epoch."""
        error = (self._error / self._norm).sqrt().item()
        self._error = self._norm = torch.zeros_like(self._error)
        return error

    def _train(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        activations = inputs[0][0]
        dense = output[0].float()
        perfect = self.scores(activations=activations)[:, :-1].topk(self._active).indices
        # The router error is relative to the perfect router's output, the layer error to dense.
        reference = (
            self.moe(down_proj=down_proj, activations=activations, chosen=perfect)
            if self._router
            else dense
        )
        with torch.enable_grad():
            logits = self.tuned.router(self._inputs.float())
            chosen = logits.topk(self._active).indices
            moe = self.moe(
                down_proj=down_proj, activations=activations, chosen=chosen, logits=logits
            )
            error, norm = (reference - moe).square().sum(), reference.square().sum()
            (error / norm).backward()
        self._error = self._error + error.detach()
        self._norm = self._norm + norm
        self._optimizer.step()
        self._optimizer.zero_grad()
        self._schedule.step()
