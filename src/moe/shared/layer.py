from typing import cast

import torch

from shared import MoeConfig

RANK = 512  # of the correction that makes up for the experts a token skips
SHARED_RANK = 128  # shared by the gate and up projections


def route(
    *, scores: torch.Tensor, active: int, weighted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the chosen experts and per-expert weights. The learned router uses Qwen's
    normalized top-k, with k folded into down_proj at export. The perfect router sums experts."""
    values, chosen = scores.topk(active)
    weights = values.softmax(-1) * active if weighted else torch.ones_like(values)
    return chosen, torch.zeros_like(scores).scatter_(-1, chosen, weights)


class Adapter(torch.nn.Module):
    """A layer's learned router and mergeable low-rank corrections for down_proj and shared MLP."""

    def __init__(self, *, hidden: int, neurons: int, experts: int, shared: int = 0) -> None:
        super().__init__()
        self.router = torch.nn.Linear(hidden, experts, bias=False)
        self.down = torch.nn.Linear(neurons, RANK, bias=False)
        self.up = torch.nn.Linear(RANK, hidden, bias=False)
        torch.nn.init.zeros_(self.up.weight)  # starts as the untuned MoE
        self.scale = torch.nn.Parameter(torch.ones(()))  # of the correction, learned per layer
        self.shared = shared
        if shared:
            self.shared_in = torch.nn.Linear(hidden, SHARED_RANK, bias=False)
            self.shared_gate = torch.nn.Linear(SHARED_RANK, shared, bias=False)
            self.shared_up = torch.nn.Linear(SHARED_RANK, shared, bias=False)
            torch.nn.init.zeros_(self.shared_gate.weight)
            torch.nn.init.zeros_(self.shared_up.weight)
            self.shared_scale = torch.nn.Parameter(torch.ones(()))

    def correction_parameters(self) -> list[torch.nn.Parameter]:
        router = set(self.router.parameters())
        return [p for p in self.parameters() if p not in router]

    def correction(self, *, activations: torch.Tensor) -> torch.Tensor:
        return self.scale * self.up(self.down(activations.float()))

    def shared_correction(
        self, *, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return `(delta_gate, delta_up)` for shared neurons, or `None` when `shared == 0`."""
        if not self.shared:
            return None
        trunk = self.shared_in(inputs.float())
        delta_gate = self.shared_scale * self.shared_gate(trunk)
        delta_up = self.shared_scale * self.shared_up(trunk)
        return delta_gate, delta_up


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
        self._weight_norms = self._down_proj.weight.detach().float().norm(dim=0)
        device = self._down_proj.weight.device
        # The shared neurons (-1) become the last expert, which every token keeps.
        self._experts = (assignment % (config.experts + 1)).to(device)
        self._routed = config.experts
        self._active = config.active_experts
        self.adapter = adapter
        self._clear_stashed()
        self._hooks = [mlp.register_forward_pre_hook(self._stash)]
        if adapter and adapter.shared:
            self._shared_idx = (assignment < 0).nonzero(as_tuple=True)[0].to(device)
            gate_proj = cast("torch.nn.Module", mlp.gate_proj)
            up_proj = cast("torch.nn.Module", mlp.up_proj)
            self._hooks += [
                gate_proj.register_forward_hook(self._stash_shared_gate),
                up_proj.register_forward_hook(self._stash_shared_up),
            ]

    def _clear_stashed(self) -> None:
        self._inputs = self._shared_gate = self._shared_up = torch.empty(0)

    def remove(self) -> None:
        """Remove the hooks, so the layer stops acting on the model."""
        for hook in self._hooks:
            hook.remove()
        self._clear_stashed()

    def _stash(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        self._inputs = inputs[0][0]

    def _stash_shared_gate(  # noqa: PLR0917
        self, _: torch.nn.Module, __: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        self._shared_gate = output[0].index_select(-1, self._shared_idx)

    def _stash_shared_up(  # noqa: PLR0917
        self, _: torch.nn.Module, __: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        self._shared_up = output[0].index_select(-1, self._shared_idx)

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
        weights: torch.Tensor,
        batch: torch.Tensor | slice = slice(None),
    ) -> torch.Tensor:
        """Combine the weighted routed experts and the always-on shared expert."""
        weights = torch.nn.functional.pad(weights[batch], (0, 1), value=1.0)
        kept = activations[batch] * weights[:, self._experts].to(activations.dtype)
        delta = self.adapter.shared_correction(inputs=self._inputs[batch]) if self.adapter else None
        if delta is not None:
            gate, up = delta
            shared = torch.nn.functional.silu(self._shared_gate[batch].float() + gate) * (
                self._shared_up[batch].float() + up
            )
            kept.index_copy_(-1, self._shared_idx, shared.to(kept.dtype))
        output = down_proj.forward(kept).float()
        return output + self.adapter.correction(activations=kept) if self.adapter else output
