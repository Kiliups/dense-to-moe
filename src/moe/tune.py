import math
from typing import cast

import torch

from moe.layer import Adapter, MoeLayer
from moe.replay import calibration_samples, feed, load_model
from shared import MoeConfig
from utils.log import logger

LEARNING_RATE = 1e-4  # per stage, it decays linearly to 0
# Tokens per optimizer step, a divisor of FORWARD_TOKENS, so the steps of a sample add up.
BATCH_TOKENS = 512


def tune(*, assignments: list[torch.Tensor], config: MoeConfig) -> list[Adapter]:
    """Distill per layer the dense MLP into its experts, each stage during config.epochs passes of
    the MoE model over the calibration tokens, so every layer learns on the inputs its earlier MoE
    layers give it: first the router learns the perfect router's experts, then the correction what
    the routed experts miss of the dense MLP output."""
    model = load_model(config=config)
    model.requires_grad_(requires_grad=False)
    samples = calibration_samples(config=config)
    steps = config.epochs * sum(math.ceil(len(tokens) / BATCH_TOKENS) for _, tokens in samples)
    layers = [
        _LayerTuner(layer=layer, assignment=assignment, config=config, steps=steps)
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
    """Takes an optimizer step per BATCH_TOKENS shuffled tokens of every forward pass, passes its
    MoE output on to the next layers and sums the layer error over the epoch."""

    def __init__(
        self, *, layer: torch.nn.Module, assignment: torch.Tensor, config: MoeConfig, steps: int
    ) -> None:
        mlp = cast("torch.nn.Module", layer.mlp)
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
        """Train from now on the router, or the correction with the router frozen."""
        self._router = router
        tuned = self.tuned.requires_grad_(requires_grad=False)
        trained = [tuned.router] if router else [tuned.down, tuned.up]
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
    ) -> torch.Tensor:
        activations = inputs[0][0]
        scores = self.scores(activations=activations)[:, :-1]
        perfect = scores.topk(self._active).indices
        # The router error is relative to the perfect router's output, the layer error to the dense
        # MLP's on the same input, as the router error after the tuning.
        reference = (
            self.moe(down_proj=down_proj, activations=activations, chosen=perfect)
            if self._router
            else output[0].float()
        )
        passed = torch.empty_like(reference)
        # Several steps per forward pass, on shuffled batches, since its tokens follow each other.
        for batch in torch.randperm(len(reference), device=reference.device).split(BATCH_TOKENS):
            expected = reference[batch]
            with torch.enable_grad():
                logits = self.tuned.router(self._inputs[batch].float())
                chosen = logits.topk(self._active).indices
                moe = self.moe(down_proj=down_proj, activations=activations[batch], chosen=chosen)
                error, norm = (expected - moe).square().sum(), expected.square().sum()
                # As MoEfication, the router learns each expert's score relative to the token's
                # top. The chunk's top is an outlier token's, which leaves the other tokens' targets
                # near 0.
                targets = scores[batch] / scores[batch].max(dim=1, keepdim=True).values
                bce = torch.nn.functional.binary_cross_entropy_with_logits
                (bce(logits, targets) if self._router else error / norm).backward()
            self._error = self._error + error.detach()
            self._norm = self._norm + norm
            passed[batch] = moe.detach()
            self._optimizer.step()
            self._optimizer.zero_grad()
            self._schedule.step()
        return passed.to(output.dtype)[None]
