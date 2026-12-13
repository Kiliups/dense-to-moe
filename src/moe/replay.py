import math
from typing import cast

import torch

from moe.shared import calibration_samples, feed, load_model
from shared import MoeConfig
from utils import SEED

SHARED_QUANTILE = 0.75  # of a neuron's contributions per token, the highest are shared
# Random ±1 sums of a neuron's contributions per token, whose dot products estimate those of the
# contributions themselves, which would not fit in memory.
SKETCH = 1024


def replay(*, config: MoeConfig) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return per layer the SKETCH x neurons sketch of the contributions and each neuron's
    SHARED_QUANTILE of its contributions, averaged over the forward passes."""
    model = load_model(config=config)
    layers = [_Layer(mlp=layer.mlp) for layer in model.model.layers]
    feed(model=model, samples=calibration_samples(config=config), description="replaying")
    return [(layer.profiles(), layer.quantiles()) for layer in layers]


class _Layer:
    """Collects a SKETCH of each neuron's contributions |a|·‖w‖ per token and its contribution
    quantile."""

    def __init__(self, *, mlp: torch.nn.Module) -> None:
        down_proj = cast("torch.nn.Linear", mlp.down_proj)
        self._weight_norms = down_proj.weight.float().norm(dim=0)
        self._quantiles = torch.zeros_like(self._weight_norms)
        self._sums = torch.zeros_like(self._weight_norms)
        self._sketch = self._weight_norms.new_zeros(SKETCH, len(self._weight_norms))
        self._signs = self._weight_norms.new_zeros(SKETCH)
        self._generator = torch.Generator(self._weight_norms.device).manual_seed(SEED)
        self._tokens = 0
        down_proj.register_forward_pre_hook(self._contribute)

    def _contribute(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        contributions = inputs[0][0].float().abs() * self._weight_norms
        rank = math.ceil(SHARED_QUANTILE * len(contributions))
        self._quantiles += contributions.kthvalue(rank, dim=0).values * len(contributions)
        self._sums += contributions.sum(dim=0)
        self._tokens += len(contributions)
        bits = torch.randint(
            2,
            (SKETCH, len(contributions)),
            generator=self._generator,
            device=contributions.device,
            dtype=torch.bfloat16,
        )
        signs = bits * 2 - 1
        self._sketch += torch.mm(signs, contributions.bfloat16(), out_dtype=torch.float32)
        self._signs += signs.sum(dim=1, dtype=torch.float32)

    def quantiles(self) -> torch.Tensor:
        return (self._quantiles / self._tokens).cpu()

    def profiles(self) -> torch.Tensor:
        # Minus each neuron's mean, so k-means groups neurons by their tokens, not their size.
        return (self._sketch - self._signs[:, None] * (self._sums / self._tokens)).cpu()
