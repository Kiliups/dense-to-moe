import math
from typing import cast

import torch

from moe.shared import Adapter, MoeLayer
from shared import MoeConfig

LEARNING_RATE = 1e-3
BATCH_TOKENS = 512
TEMPERATURE = 0.1  # of the router's targets, of scores relative to the token's top


class RouterTrainer(MoeLayer):
    def __init__(
        self,
        *,
        layer: torch.nn.Module,
        assignment: torch.Tensor,
        config: MoeConfig,
        samples: list[tuple[str, list[int]]],
    ) -> None:
        mlp = cast("torch.nn.Module", layer.mlp)
        down_proj = cast("torch.nn.Linear", mlp.down_proj)
        self.tuned = Adapter(
            hidden=down_proj.out_features, neurons=down_proj.in_features, experts=config.experts
        ).to(down_proj.weight.device)
        super().__init__(mlp=mlp, assignment=assignment, config=config, adapter=self.tuned)
        gate = cast("torch.nn.Linear", mlp.gate_proj).weight.float()
        routed = self._experts < config.experts
        router = self.tuned.requires_grad_(requires_grad=False).router.weight
        with torch.no_grad():
            router.zero_()
            router.index_add_(0, self._experts[routed], gate[routed]).div_(config.expert_width)
        self._optimizer = torch.optim.AdamW(
            [router.requires_grad_()], lr=LEARNING_RATE, weight_decay=0.0
        )
        steps = config.router_epochs * sum(
            math.ceil(len(tokens) / BATCH_TOKENS) for _, tokens in samples
        )
        self._schedule = torch.optim.lr_scheduler.LinearLR(
            self._optimizer, start_factor=1.0, end_factor=0.0, total_iters=steps
        )
        self._error = self._norm = torch.zeros((), device=down_proj.weight.device)
        self._hooks.append(down_proj.register_forward_hook(self._train))

    def epoch_error(self) -> float:
        """Return the relative error since the last call, averaged over the epoch."""
        error = (self._error / self._norm).sqrt().item()
        self._error = self._norm = torch.zeros_like(self._error)
        return error

    def _train(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], _: torch.Tensor
    ) -> None:
        activations = inputs[0][0]
        scores = self.scores(activations=activations)[:, :-1]
        perfect = scores.topk(self._active).indices
        reference = self.moe(down_proj=down_proj, activations=activations, chosen=perfect)
        # Several steps per forward pass, on shuffled batches, since its tokens follow each other.
        for batch in torch.randperm(len(reference), device=reference.device).split(BATCH_TOKENS):
            with torch.enable_grad():
                logits = self.tuned.router(self._inputs[batch].float())
                # The router learns per token the softmax of each expert's score relative to the
                # token's top, so TEMPERATURE holds for every token. The chunk's top is an outlier
                # token's, which leaves the other tokens' targets near uniform.
                relative = scores[batch] / scores[batch].max(dim=1, keepdim=True).values
                targets = (relative / TEMPERATURE).softmax(dim=1)
                torch.nn.functional.cross_entropy(logits, targets).backward()
            chosen = logits.detach().topk(self._active).indices
            moe = self.moe(down_proj=down_proj, activations=activations[batch], chosen=chosen)
            self._error = self._error + (reference[batch] - moe).square().sum()
            self._norm = self._norm + reference[batch].square().sum()
            self._optimizer.step()
            self._optimizer.zero_grad()
            self._schedule.step()
