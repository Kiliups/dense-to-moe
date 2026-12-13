import math
from typing import cast

import torch

from moe.shared import Adapter, MoeLayer
from shared import MoeConfig

LEARNING_RATE = 1e-3
BATCH_TOKENS = 512


class LayerTrainer(MoeLayer):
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
        trained = [adapter.down.weight, adapter.up.weight, adapter.scale]
        self._optimizer = torch.optim.AdamW(
            [p.requires_grad_() for p in trained], lr=LEARNING_RATE, weight_decay=0.0
        )
        steps = config.layer_epochs * sum(
            math.ceil(len(tokens) / BATCH_TOKENS) for _, tokens in samples
        )
        self._schedule = torch.optim.lr_scheduler.LinearLR(
            self._optimizer, start_factor=1.0, end_factor=0.0, total_iters=steps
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

    def epoch_error(self) -> float:
        """Return the relative error since the last call, averaged over the epoch."""
        error = (self._error / self._norm).sqrt().item()
        self._error = self._norm = torch.zeros_like(self._error)
        return error

    def _stash_target(  # noqa: PLR0917
        self, _: torch.nn.Module, __: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        if self.dense:
            self._target = output[0]

    def _stash_residual(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        self._residual = inputs[0][0]

    def _train(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor | None:
        if self.dense:
            return None
        activations = inputs[0][0]
        # What the MLP has to add to reach the dense hidden state.
        reference = self._target.float() - self._residual.float()
        passed = torch.empty_like(reference)
        # Several steps per forward pass, on shuffled batches, since its tokens follow each other.
        for batch in torch.randperm(len(reference), device=reference.device).split(BATCH_TOKENS):
            expected = reference[batch]
            chosen = self.tuned.router(self._inputs[batch].float()).topk(self._active).indices
            with torch.enable_grad():
                moe = self.moe(down_proj=down_proj, activations=activations[batch], chosen=chosen)
                error, norm = (expected - moe).square().sum(), expected.square().sum()
                (error / norm).backward()
            self._error = self._error + error.detach()
            self._norm = self._norm + norm
            passed[batch] = moe.detach()
            self._optimizer.step()
            self._optimizer.zero_grad()
            self._schedule.step()
        return passed.to(output.dtype)[None]
