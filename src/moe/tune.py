import math

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from moe.layer import Adapter, MoeLayer
from moe.replay import FORWARD_TOKENS, calibration_samples, feed, load_model
from shared import MoeConfig

LEARNING_RATE = 1e-2  # optimistic start, it decays linearly to 0


def tune(*, assignments: list[torch.Tensor], config: MoeConfig) -> list[Adapter]:
    """Distill per layer the dense MLP into its experts during config.epochs passes of the dense
    model over the calibration tokens: the router learns the perfect router's experts, the
    correction what the learned router's experts miss of the dense output."""
    model = load_model(config=config)
    model.requires_grad_(requires_grad=False)
    samples = calibration_samples(config=config) * config.epochs
    steps = sum(math.ceil(len(tokens) / FORWARD_TOKENS) for _, tokens in samples)
    layers = [
        _LayerTuner(mlp=layer.mlp, assignment=assignment, config=config, steps=steps)
        for layer, assignment in zip(model.model.layers, assignments, strict=True)
    ]
    feed(model=model, samples=samples, description="tuning")
    return [layer.tuned for layer in layers]


class _LayerTuner(MoeLayer):
    """Takes one optimizer step per forward pass, on the layer's dense input and output."""

    def __init__(
        self, *, mlp: torch.nn.Module, assignment: torch.Tensor, config: MoeConfig, steps: int
    ) -> None:
        super().__init__(mlp=mlp, assignment=assignment, config=config, adapter=None)
        down_proj = self._down_proj
        self.tuned = Adapter(
            hidden=down_proj.out_features, neurons=down_proj.in_features, experts=config.experts
        ).to(down_proj.weight.device)
        self.adapter = self.tuned
        self._optimizer = torch.optim.AdamW(self.tuned.parameters(), lr=LEARNING_RATE)
        self._schedule = torch.optim.lr_scheduler.LinearLR(
            self._optimizer, start_factor=1.0, end_factor=0.0, total_iters=steps
        )
        down_proj.register_forward_hook(self._train)

    def _train(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        activations = inputs[0][0]
        dense = output[0].float()
        perfect = self.scores(activations=activations)[:, :-1].topk(self._active).indices
        with torch.enable_grad():
            logits = self.tuned.router(self._inputs.float())
            targets = torch.zeros_like(logits).scatter_(1, perfect, 1.0)
            chosen = logits.topk(self._active).indices
            moe = self.moe(down_proj=down_proj, activations=activations, chosen=chosen)
            error = (dense - moe).square().sum() / dense.square().sum()
            (error + binary_cross_entropy_with_logits(logits, targets)).backward()
        self._optimizer.step()
        self._optimizer.zero_grad()
        self._schedule.step()
