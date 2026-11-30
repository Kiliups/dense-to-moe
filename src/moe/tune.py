import math
from functools import partial
from typing import cast

import torch

from moe.layer import Adapter, MoeLayer
from moe.replay import calibration_samples, feed, load_model
from shared import MoeConfig
from utils.log import logger

LEARNING_RATE = 1e-3  # per stage, it decays linearly to 0
# Tokens per optimizer step, a divisor of FORWARD_TOKENS, so the steps of a sample add up.
BATCH_TOKENS = 512
TEMPERATURE = 0.1  # of the router's targets, of scores relative to the token's top


def tune(*, assignments: list[torch.Tensor], config: MoeConfig) -> list[Adapter]:
    """Distill per layer the dense MLP into its experts, each stage during config.epochs passes of
    the dense model over the calibration tokens: first the router learns the perfect router's
    experts, then the correction what the MoE layers miss of the dense hidden state."""
    model = load_model(config=config)
    model.requires_grad_(requires_grad=False)
    samples = calibration_samples(config=config)
    steps = config.epochs * sum(math.ceil(len(tokens) / BATCH_TOKENS) for _, tokens in samples)
    layers = [
        _LayerTuner(layer=layer, assignment=assignment, config=config, steps=steps)
        for layer, assignment in zip(model.model.layers, assignments, strict=True)
    ]
    modes = [partial(_set_dense, layers=layers, dense=dense) for dense in (True, False)]
    for stage, error in (("router", "router error"), ("correction", "layer error")):
        for layer in layers:
            layer.start(router=stage == "router")
        for epoch in range(1, config.epochs + 1):
            feed(
                model=model,
                samples=samples,
                description=f"tuning the {stage}",
                modes=modes[:1] if stage == "router" else modes,
            )
            mean = sum(layer.epoch_error() for layer in layers) / len(layers)
            logger.info(f"{stage} epoch {epoch}/{config.epochs}: {error} {mean:.1%}")
    return [layer.tuned for layer in layers]


def _set_dense(*, layers: list["_LayerTuner"], dense: bool) -> None:
    for layer in layers:
        layer.dense = dense


class _LayerTuner(MoeLayer):
    """Takes an optimizer step per BATCH_TOKENS shuffled tokens of every forward pass, the
    correction's on the MoE model, and sums the layer error over the epoch."""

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
        self.dense = True
        self._target = self._residual = torch.empty(0)
        layer.register_forward_hook(self._stash_target)
        cast("torch.nn.Module", layer.post_attention_layernorm).register_forward_pre_hook(
            self._stash_residual
        )
        down_proj.register_forward_hook(self._train)

    def _stash_target(  # noqa: PLR0917
        self, _: torch.nn.Module, __: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        if self.dense:
            self._target = output[0]

    def _stash_residual(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        self._residual = inputs[0][0]

    def start(self, *, router: bool) -> None:
        """Train from now on the router, or the correction with the router frozen."""
        self._router = router
        tuned = self.tuned.requires_grad_(requires_grad=False)
        trained = (
            [tuned.router.weight] if router else [tuned.down.weight, tuned.up.weight, tuned.scale]
        )
        self._optimizer = torch.optim.AdamW([p.requires_grad_() for p in trained], lr=LEARNING_RATE)
        self._schedule = torch.optim.lr_scheduler.LinearLR(
            self._optimizer, start_factor=1.0, end_factor=0.1, total_iters=self._steps
        )

    def epoch_error(self) -> float:
        """Return the relative error since the last call, averaged over the epoch."""
        error = (self._error / self._norm).sqrt().item()
        self._error = self._norm = torch.zeros_like(self._error)
        return error

    def _train(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor | None:
        if self.dense != self._router:
            return None
        activations = inputs[0][0]
        scores = self.scores(activations=activations)[:, :-1]
        perfect = scores.topk(self._active).indices
        # The router error is relative to the perfect router's output, the layer error to what the
        # MLP has to add to reach the dense hidden state.
        reference = (
            self.moe(down_proj=down_proj, activations=activations, chosen=perfect)
            if self._router
            else self._target.float() - self._residual.float()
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
                # The router learns per token the softmax of each expert's score relative to the
                # token's top, so TEMPERATURE holds for every token. The chunk's top is an outlier
                # token's, which leaves the other tokens' targets near uniform.
                relative = scores[batch] / scores[batch].max(dim=1, keepdim=True).values
                targets = (relative / TEMPERATURE).softmax(dim=1)
                ce = torch.nn.functional.cross_entropy
                (ce(logits, targets) if self._router else error / norm).backward()
            self._error = self._error + error.detach()
            self._norm = self._norm + norm
            passed[batch] = moe.detach()
            self._optimizer.step()
            self._optimizer.zero_grad()
            self._schedule.step()
        return None if self._router else passed.to(output.dtype)[None]
