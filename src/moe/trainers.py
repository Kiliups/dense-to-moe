import math
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import Self, override

import torch
from torch.nn.functional import mse_loss

from moe.layer import Adapter, Layer, MoeMlp, route

BATCH_TOKENS = 512
ROUTER_LEARNING_RATE = 3e-4
CORRECTION_LEARNING_RATE = 1e-3
MAX_GRAD_NORM = 1.0


def optimizer_steps(*, epochs: int, lengths: Iterable[int]) -> int:
    return epochs * sum(math.ceil(length / BATCH_TOKENS) for length in lengths)


class _Trainer(MoeMlp):
    def _optimize(
        self, *, parameters: Iterable[torch.nn.Parameter], learning_rate: float, steps: int
    ) -> None:
        optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=0.0)
        self.schedule = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.0, total_iters=steps
        )
        self.error = self.norm = torch.zeros((), device=self.neuron_experts.device)

    def epoch_error(self) -> float:
        error = (self.error / self.norm.clamp_min(1e-8)).sqrt().item()
        self.error = self.norm = torch.zeros_like(self.error)
        return error

    def _shuffled_batches(self, *, rows: int) -> tuple[torch.Tensor, ...]:
        return torch.randperm(rows, device=self.neuron_experts.device).split(BATCH_TOKENS)

    def _relative_error(self, *, moe: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
        error, norm = (expected - moe).square().sum(), expected.square().sum()
        self.error = self.error + error.detach()
        self.norm = self.norm + norm
        return error / norm.clamp_min(1e-8)

    def _step(self) -> None:
        self.schedule.optimizer.step()
        self.schedule.optimizer.zero_grad()
        self.schedule.step()


class RouterTrainer(_Trainer):
    def __init__(self, *, layer: Layer, steps: int) -> None:
        super().__init__(layer=layer)
        config = layer.config
        down_proj = self.mlp.down_proj
        self.tuned = Adapter(
            hidden=down_proj.out_features, neurons=down_proj.in_features, experts=config.experts
        ).to(down_proj.weight.device)
        router = self.tuned.requires_grad_(requires_grad=False).router
        routed = self.neuron_experts != self.shared_expert
        with torch.no_grad():
            gate_rows = self.mlp.gate_proj.weight[routed].float()
            router.weight.zero_().index_add_(0, self.neuron_experts[routed], gate_rows)
            router.weight.div_(config.expert_width)
        self._optimize(
            parameters=router.requires_grad_().parameters(),
            learning_rate=ROUTER_LEARNING_RATE,
            steps=steps,
        )
        self.best_error = math.inf
        self.best_weight = router.weight.detach().clone()

    @override
    def epoch_error(self) -> float:
        error = super().epoch_error()
        if error < self.best_error:
            self.best_error = error
            self.best_weight = self.tuned.router.weight.detach().clone()
        return error

    @torch.no_grad()
    def best_adapter(self) -> Adapter:
        self.tuned.router.weight.copy_(self.best_weight)
        return self.tuned.requires_grad_(requires_grad=False)

    @override
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        chunk = self.chunk(hidden=hidden)
        scores = self.scores(activations=chunk.activations)
        relative_scores = scores / scores.abs().amax(dim=1, keepdim=True).clamp_min(1e-8)
        expected = self.mlp.down_proj(chunk.activations).float()
        passed = torch.empty_like(expected)
        for batch in self._shuffled_batches(rows=len(expected)):
            with torch.enable_grad():
                logits = self.tuned.router(chunk.inputs[batch].float())
                _, weights = route(scores=logits, active=self.active)
                moe = self.moe(chunk=chunk.select(rows=batch), weights=weights)
                score_loss = mse_loss(logits, relative_scores[batch])
                (score_loss + self._relative_error(moe=moe, expected=expected[batch])).backward()
            passed[batch] = moe.detach()
            self._step()
        return passed.to(hidden.dtype)[None]


class CorrectionTrainer(_Trainer):
    def __init__(self, *, layer: Layer, adapter: Adapter, steps: int) -> None:
        super().__init__(layer=layer, adapter=adapter.requires_grad_(requires_grad=False))
        self._optimize(
            parameters=[p.requires_grad_() for p in adapter.correction_parameters()],
            learning_rate=CORRECTION_LEARNING_RATE,
            steps=steps,
        )
        self.dense = True
        self.frozen = False
        self._target = self._residual = torch.empty(0)
        # Muse normalizes the MLP output before adding it to the residual.
        self._post_norm = getattr(layer.decoder, "post_feedforward_layernorm", torch.nn.Identity())

    @override
    @contextmanager
    def installed(self) -> Iterator[Self]:
        # The target and residual are decoder states outside the MLP.
        decoder = self.layer.decoder
        pre_norm = getattr(decoder, "pre_feedforward_layernorm", decoder.post_attention_layernorm)
        with (
            super().installed(),
            decoder.register_forward_hook(self._stash_target),
            pre_norm.register_forward_pre_hook(self._stash_residual),
        ):
            yield self

    def freeze(self) -> None:
        self.adapter.requires_grad_(requires_grad=False)
        self.frozen = True
        del self.schedule

    def _stash_target(  # noqa: PLR0917
        self, _: torch.nn.Module, __: tuple[torch.Tensor, ...], output: torch.Tensor
    ) -> None:
        if self.dense and not self.frozen:
            self._target = output[0]

    def _stash_residual(self, _: torch.nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:  # noqa: PLR0917
        if not self.dense and not self.frozen:
            self._residual = inputs[0][0]

    @override
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.dense:
            return self.mlp(hidden)
        if self.frozen:
            return super().forward(hidden)
        chunk = self.chunk(hidden=hidden)
        _, weights = self.choose(chunk=chunk)
        # The MLP must add the difference to recover the dense hidden state.
        expected = self._target.float() - self._residual.float()
        self._target = self._residual = torch.empty(0)
        passed = torch.empty_like(expected)
        for batch in self._shuffled_batches(rows=len(expected)):
            with torch.enable_grad():
                moe = self.moe(chunk=chunk.select(rows=batch), weights=weights[batch])
                self._relative_error(moe=self._post_norm(moe), expected=expected[batch]).backward()
            passed[batch] = moe.detach()
            torch.nn.utils.clip_grad_norm_(self.adapter.parameters(), MAX_GRAD_NORM)
            self._step()
        return passed.to(hidden.dtype)[None]
