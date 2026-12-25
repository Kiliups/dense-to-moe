import torch
from torch import nn

from moe.c_clustering import pair_rounds
from moe.d_router import Router
from shared import MoeConfig

REGROUP_STEPS = 64
WARMUP_STEPS = 4096
COST_DECAY = 0.99


class JointRouter(Router):
    """Also swap neurons between experts while training when that lowers the layer error."""

    def __init__(self, *, mlp: nn.Module, experts: torch.Tensor, config: MoeConfig) -> None:
        super().__init__(mlp=mlp, experts=experts, config=config)
        self.rounds = pair_rounds(count=config.experts, device=self.experts.device)
        self.weight_energy = mlp.down_proj.weight.detach().float().square().sum(dim=0)
        self.costs = self.weight_energy.new_zeros(len(self.experts), config.experts)
        self.steps = 0

    def learn(
        self,
        *,
        activations: torch.Tensor,
        weights: torch.Tensor,
        remaining: torch.Tensor,
        loss_scale: torch.Tensor,
    ) -> None:
        super().learn(
            activations=activations, weights=weights, remaining=remaining, loss_scale=loss_scale
        )
        # Add up how each neuron would change the loss in each expert, compared to being off.
        output_weights = self.mlp.down_proj.weight
        directions = remaining[0].to(output_weights.dtype) @ output_weights
        overlaps = activations[0].float() * directions.float()
        energies = activations[0].float().square() * self.weight_energy
        # Without the neuron, the remaining error would also contain its current output.
        overlaps += energies * self.gate_neurons(weights=weights)[0]
        scale = loss_scale[0, :, None]
        self.costs += (energies * scale).T @ weights[0].square()
        self.costs -= 2 * (overlaps * scale).T @ weights[0]
        self.steps += 1
        if self.steps % REGROUP_STEPS == 0:
            if self.steps >= WARMUP_STEPS:
                self.swap(*self.rounds[self.steps // REGROUP_STEPS % len(self.rounds)])
            self.costs *= COST_DECAY

    def swap(self, first: torch.Tensor, second: torch.Tensor) -> None:  # noqa: PLR0917
        """Make the best swap in each pair of experts."""
        left, right = self.members[first], self.members[second]
        here, there = first[:, None], second[:, None]
        left_gain, i = (self.costs[left, here] - self.costs[left, there]).max(dim=1)
        right_gain, j = (self.costs[right, there] - self.costs[right, here]).max(dim=1)
        improved = left_gain + right_gain > 0
        self.experts[left[improved, i[improved]]] = second[improved]
        self.experts[right[improved, j[improved]]] = first[improved]
        self.group_neurons()
