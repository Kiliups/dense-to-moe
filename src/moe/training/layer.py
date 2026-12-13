import math
from typing import cast

import torch

from moe.shared import Adapter, MoeLayer, route
from shared import MoeConfig

LEARNING_RATE = 1e-3
BATCH_TOKENS = 512
MAX_GRAD_NORM = 1.0


class LayerTrainer(MoeLayer):
    _schedule: torch.optim.lr_scheduler.LinearLR | None

    def __init__(
        self,
        *,
        layer: torch.nn.Module,
        assignment: torch.Tensor,
        config: MoeConfig,
        adapter: Adapter,
        samples: list[tuple[str, list[int]]],
    ) -> None:
        mlp = cast("torch.nn.Module", layer.mlp)
        super().__init__(mlp=mlp, assignment=assignment, config=config, adapter=adapter)
        self.tuned = adapter.requires_grad_(requires_grad=False)
        trained = adapter.correction_parameters()
        optimizer = torch.optim.AdamW(
            [p.requires_grad_() for p in trained], lr=LEARNING_RATE, weight_decay=0.0
        )
        steps = config.layer_epochs * sum(
            math.ceil(len(tokens) / BATCH_TOKENS) for _, tokens in samples
        )
        self._schedule = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.0, total_iters=steps
        )
        self._error = self._norm = torch.zeros((), device=self._down_proj.weight.device)
        self.dense = True
        self._target = self._residual = torch.empty(0)
        norm = cast("torch.nn.Module", layer.post_attention_layernorm)
        self._hooks += [
            layer.register_forward_hook(self._stash_target),
            norm.register_forward_pre_hook(self._stash_residual),
            self._down_proj.register_forward_hook(self._train),
        ]

    def freeze(self) -> None:
        """Freeze this layer's adapter and release its optimizer state."""
        self.tuned.requires_grad_(requires_grad=False)
        self._schedule = None

    def epoch_error(self) -> float:
        """Return the relative error since the last call, averaged over the epoch."""
        error = (self._error / self._norm.clamp_min(1e-8)).sqrt().item()
        self._error = self._norm = torch.zeros_like(self._error)
        return error

    def _stash_target(  # noqa: PLR0917
        self, _: torch.nn.Module, __: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        if self.dense and self._schedule is not None:
            self._target = output[0]

    def _stash_residual(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        if not self.dense and self._schedule is not None:
            self._residual = inputs[0][0]

    def _train(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor | None:
        if self.dense:
            self._clear_stashed()
            return None
        activations = inputs[0][0]
        _, weights = route(scores=self.tuned.router(self._inputs.float()), active=self._active)
        if self._schedule is None:
            moe = self.moe(down_proj=down_proj, activations=activations, weights=weights)
            self._clear_stashed()
            return moe.to(output.dtype)[None]
        # What the MLP has to add to reach the dense hidden state.
        reference = self._target.float() - self._residual.float()
        self._target = self._residual = torch.empty(0)
        passed = torch.empty_like(reference)
        # Several steps per forward pass, on shuffled batches, since its tokens follow each other.
        for batch in torch.randperm(len(reference), device=reference.device).split(BATCH_TOKENS):
            expected = reference[batch]
            with torch.enable_grad():
                moe = self.moe(
                    down_proj=down_proj,
                    activations=activations,
                    weights=weights,
                    batch=batch,
                )
                error, norm = (expected - moe).square().sum(), expected.square().sum()
                (error / norm.clamp_min(1e-8)).backward()
            self._error = self._error + error.detach()
            self._norm = self._norm + norm
            passed[batch] = moe.detach()
            torch.nn.utils.clip_grad_norm_(self.tuned.parameters(), MAX_GRAD_NORM)
            self._schedule.optimizer.step()
            self._schedule.optimizer.zero_grad()
            self._schedule.step()
        self._clear_stashed()
        return passed.to(output.dtype)[None]
