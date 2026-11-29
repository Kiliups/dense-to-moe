from typing import cast

import torch

from shared import MoeConfig

RANK = 64  # of the correction that makes up for the experts a token skips


class Adapter(torch.nn.Module):
    """A layer's learned router, shared expert gate and low rank correction of its shared + routed
    experts' output."""

    def __init__(self, *, hidden: int, neurons: int, experts: int) -> None:
        super().__init__()
        self.router = torch.nn.Linear(hidden, experts, bias=False)
        self.shared_gate = torch.nn.Linear(hidden, 1, bias=False)
        torch.nn.init.zeros_(self.shared_gate.weight)  # starts at the shared expert's full output
        self.down = torch.nn.Linear(neurons, RANK, bias=False)
        self.up = torch.nn.Linear(RANK, hidden, bias=False)
        torch.nn.init.zeros_(self.up.weight)  # starts as the untuned MoE

    def correction(self, *, activations: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(activations.float()))


class MoeLayer:
    """Splits a dense MLP's neurons into the shared and the routed experts of every token."""

    def __init__(
        self,
        *,
        mlp: torch.nn.Module,
        assignment: torch.Tensor,
        config: MoeConfig,
        adapter: Adapter | None,
    ) -> None:
        self._down_proj = cast("torch.nn.Linear", mlp.down_proj)
        self._weight_norms = self._down_proj.weight.float().norm(dim=0)
        # The shared neurons (-1) become the last expert, which every token keeps.
        self._experts = (assignment % (config.experts + 1)).to(self._down_proj.weight.device)
        self._routed = config.experts
        self._active = config.active_experts
        self.adapter = adapter
        self._inputs = torch.empty(0)  # the MLP input of the current tokens, which routes them
        mlp.register_forward_pre_hook(self._stash)

    def _stash(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        self._inputs = inputs[0][0]

    def scores(self, *, activations: torch.Tensor) -> torch.Tensor:
        """Return per token how much each expert contributes to the output, the shared last."""
        contributions = activations.float().abs() * self._weight_norms
        scores = contributions.new_zeros(len(contributions), self._routed + 1)
        return scores.index_add_(1, self._experts, contributions)

    def moe(
        self,
        *,
        down_proj: torch.nn.Module,
        activations: torch.Tensor,
        chosen: torch.Tensor,
        logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return per token the float output of the shared and its chosen routed experts, summed
        for the perfect router or weighted by the adapter's router logits."""
        weights = torch.zeros(len(chosen), self._routed + 1, device=chosen.device)
        if logits is None:
            weights = weights.scatter(1, chosen, 1.0)
            weights[:, -1] = 1.0
        else:
            # As Qwen3.8-Flash-Next: the routed experts weighted by their softmax probability,
            # renormalized over the chosen ones, the shared expert by the sigmoid of its gate. The
            # factors active_experts and 2 keep the untuned MoE at the summed output, they fold
            # into the experts' down_proj.
            probabilities = logits.softmax(dim=-1, dtype=torch.float)
            top = probabilities.gather(1, chosen)
            weights = weights.scatter(1, chosen, self._active * top / top.sum(dim=-1, keepdim=True))
            soft = self._active * probabilities
            weights[:, :-1] = weights[:, :-1].detach() + soft - soft.detach()
            weights[:, -1:] = 2 * torch.sigmoid(self.adapter.shared_gate(self._inputs.float()))
        kept = activations * weights[:, self._experts].to(activations.dtype)
        output = down_proj.forward(kept).float()
        return output + self.adapter.correction(activations=kept) if self.adapter else output
