from typing import cast

import torch

from shared import MoeConfig

RANK = 512  # of the correction that makes up for the experts a token skips
EXPERT_RANK = 128  # of every expert's gate and up projections, shared by both


def route(
    *, scores: torch.Tensor, active: int, weighted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the chosen experts and per-expert weights. The learned router uses Qwen's
    normalized top-k, with k folded into down_proj at export. The perfect router sums experts."""
    values, chosen = scores.topk(active)
    weights = values.softmax(-1) * active if weighted else torch.ones_like(values)
    return chosen, torch.zeros_like(scores).scatter_(-1, chosen, weights)


def alignment(
    *, activations: torch.Tensor, weight: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    """Signed projection of each neuron's output onto the target direction."""
    direction = torch.nn.functional.normalize(target.float(), dim=-1)
    return activations.float() * (direction.to(weight.dtype) @ weight).float()


class Adapter(torch.nn.Module):
    """A layer's learned router and mergeable low-rank corrections for down_proj and every
    expert's gate and up projections."""

    def __init__(self, *, hidden: int, neurons: int, experts: int) -> None:
        super().__init__()
        self.active: int | None = None
        self.router = torch.nn.Linear(hidden, experts, bias=False)
        self.neurons = neurons
        self.set_rank(rank=RANK)
        self.scale = torch.nn.Parameter(torch.ones(()))  # of the correction, learned per layer
        self.experts_in = torch.nn.Linear(hidden, EXPERT_RANK, bias=False)
        self.experts_gate = torch.nn.Linear(EXPERT_RANK, neurons, bias=False)
        self.experts_up = torch.nn.Linear(EXPERT_RANK, neurons, bias=False)
        torch.nn.init.zeros_(self.experts_gate.weight)
        torch.nn.init.zeros_(self.experts_up.weight)
        self.experts_scale = torch.nn.Parameter(torch.ones(()))

    def set_rank(self, *, rank: int) -> None:
        """Initialize the down-projection correction before training it."""
        device = self.router.weight.device
        self.down = torch.nn.Linear(self.neurons, rank, bias=False, device=device)
        self.up = torch.nn.Linear(rank, self.router.in_features, bias=False, device=device)
        torch.nn.init.zeros_(self.up.weight)
        self.down.requires_grad_(self.router.weight.requires_grad)
        self.up.requires_grad_(self.router.weight.requires_grad)

    def correction_parameters(self) -> list[torch.nn.Parameter]:
        router = set(self.router.parameters())
        return [p for p in self.parameters() if p not in router]

    def correction(self, *, activations: torch.Tensor) -> torch.Tensor:
        return self.scale * self.up(self.down(activations.float()))

    def expert_correction(self, *, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(delta_gate, delta_up)` for every neuron."""
        trunk = self.experts_scale * self.experts_in(inputs.float())
        return self.experts_gate(trunk), self.experts_up(trunk)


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
        if not config.reconstruction_routing:
            self._weight_norms = self._down_proj.weight.detach().float().norm(dim=0)
        device = self._down_proj.weight.device
        # The shared neurons (-1) become the last expert, which every token keeps.
        self._experts = (assignment % (config.experts + 1)).to(device)
        self._routed = config.experts
        self._active = adapter.active if adapter and adapter.active else config.active_experts
        self._reconstruction = config.reconstruction_routing
        self.adapter = adapter
        self._clear_stashed()
        self._hooks = [mlp.register_forward_pre_hook(self._stash)]
        if adapter:
            gate_proj = cast("torch.nn.Module", mlp.gate_proj)
            up_proj = cast("torch.nn.Module", mlp.up_proj)
            self._hooks += [
                gate_proj.register_forward_hook(self._stash_gate),
                up_proj.register_forward_hook(self._stash_up),
            ]

    def _clear_stashed(self) -> None:
        self._inputs = self._gate = self._up = torch.empty(0)

    def remove(self) -> None:
        """Remove the hooks, so the layer stops acting on the model."""
        for hook in self._hooks:
            hook.remove()
        self._clear_stashed()

    def _stash(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        self._inputs = inputs[0][0]

    def _stash_gate(  # noqa: PLR0917
        self, _: torch.nn.Module, __: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        self._gate = output[0]

    def _stash_up(  # noqa: PLR0917
        self, _: torch.nn.Module, __: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        self._up = output[0]

    def scores(self, *, activations: torch.Tensor) -> torch.Tensor:
        """Account for cancellation in the residual after sharing."""
        if self._reconstruction:
            weight = self._down_proj.weight.detach()
            routed = activations.masked_fill(self._experts == self._routed, 0)
            target = torch.nn.functional.linear(routed, weight)
            contributions = alignment(activations=routed, weight=weight, target=target)
        else:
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
        activations = activations[batch]
        if self.adapter:
            gate, up = self.adapter.expert_correction(inputs=self._inputs[batch])
            corrected = torch.nn.functional.silu(self._gate[batch].float() + gate) * (
                self._up[batch].float() + up
            )
            activations = corrected.to(activations.dtype)
        kept = activations * weights[:, self._experts].to(activations.dtype)
        output = down_proj.forward(kept).float()
        return output + self.adapter.correction(activations=kept) if self.adapter else output
