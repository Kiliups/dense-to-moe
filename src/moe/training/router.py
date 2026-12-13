import math
from typing import cast

import torch

from moe.shared import Adapter, MoeLayer
from shared import MoeConfig

LEARNING_RATE = 1e-3
BATCH_TOKENS = 512
TEMPERATURE = 0.25  # of the router's targets, of scores relative to the token's top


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
            hidden=down_proj.out_features,
            neurons=down_proj.in_features,
            experts=config.experts,
            shared=(assignment < 0).sum().item(),
        ).to(down_proj.weight.device)
        super().__init__(mlp=mlp, assignment=assignment, config=config, adapter=None)
        gate = cast("torch.nn.Linear", mlp.gate_proj).weight.float()
        routed = self._experts < config.experts
        router = self.tuned.requires_grad_(requires_grad=False).router
        with torch.no_grad():
            router.weight.zero_()
            router.weight.index_add_(0, self._experts[routed], gate[routed])
            router.weight.div_(config.expert_width)
            router.bias.zero_()
        self._optimizer = torch.optim.AdamW(
            router.requires_grad_().parameters(), lr=LEARNING_RATE, weight_decay=0.0
        )
        steps = config.router_epochs * sum(
            math.ceil(len(tokens) / BATCH_TOKENS) for _, tokens in samples
        )
        self._schedule = torch.optim.lr_scheduler.LinearLR(
            self._optimizer, start_factor=1.0, end_factor=0.0, total_iters=steps
        )
        self._pos_weight = gate.new_tensor((config.experts - self._active) / self._active)
        self._error = self._norm = torch.zeros((), device=down_proj.weight.device)
        # Epoch 1 warms up on dense inputs; later epochs route MoE outputs to match inference.
        self.moe_input = False
        self._hooks.append(down_proj.register_forward_hook(self._train))

    def epoch_error(self) -> float:
        """Return the relative error since the last call, averaged over the epoch."""
        error = (self._error / self._norm.clamp_min(1e-8)).sqrt().item()
        self._error = self._norm = torch.zeros_like(self._error)
        return error

    def _train(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor | None:
        activations = inputs[0][0]
        scores = self.scores(activations=activations)[:, :-1]
        perfect = scores.topk(self._active).indices
        chosen = torch.empty_like(perfect)
        # Learn both membership in the top k and the relative contribution of each expert.
        membership = torch.zeros_like(scores).scatter_(1, perfect, 1.0)
        relative = scores / scores.amax(dim=1, keepdim=True).clamp_min(1e-8)
        targets = (relative / TEMPERATURE).softmax(dim=1)
        # Several steps per forward pass, on shuffled batches, since its tokens follow each other.
        for batch in torch.randperm(len(scores), device=scores.device).split(BATCH_TOKENS):
            with torch.enable_grad():
                logits = self.tuned.router(self._inputs[batch].float())
                bce = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, membership[batch], pos_weight=self._pos_weight
                )
                (bce + torch.nn.functional.cross_entropy(logits, targets[batch])).backward()
            chosen[batch] = logits.detach().topk(self._active).indices
            self._optimizer.step()
            self._optimizer.zero_grad()
            self._schedule.step()
        self._clear_stashed()
        reference = self.moe(down_proj=down_proj, activations=activations, chosen=perfect)
        moe = self.moe(down_proj=down_proj, activations=activations, chosen=chosen)
        self._error = self._error + (reference - moe).square().sum()
        self._norm = self._norm + reference.square().sum()
        return moe.to(output.dtype)[None] if self.moe_input else None
