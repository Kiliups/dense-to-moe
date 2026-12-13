from typing import cast

import torch

from moe.shared import CHUNK, calibration_samples, feed, load_model
from shared import MoeConfig
from utils import SEED


def replay(*, config: MoeConfig) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return per layer the CHUNK x neurons sketch of the centered contributions and each
    neuron's sum of the square roots of its contributions."""
    model = load_model(config=config)
    layers = [LayerProfile(mlp=layer.mlp) for layer in model.model.layers]
    feed(model=model, samples=calibration_samples(config=config), description="replaying")
    return [layer.finish() for layer in layers]


class LayerProfile:
    """Collects of each neuron's contributions |a|·‖w‖ per token CHUNK sums with random ±1
    signs, whose dot products estimate those of the contributions themselves, which would not fit
    in memory, and the sum of their square roots."""

    def __init__(self, *, mlp: torch.nn.Module) -> None:
        down_proj = cast("torch.nn.Linear", mlp.down_proj)
        self._weight_norms = down_proj.weight.float().norm(dim=0)
        # A contribution x on a share p of the tokens adds up to p·√x, so the most shared neurons
        # contribute on many tokens, not only much.
        self._roots = torch.zeros_like(self._weight_norms)
        self._sketch = self._weight_norms.new_zeros(CHUNK, len(self._weight_norms))
        self._signs = self._weight_norms.new_zeros(CHUNK)
        self._generator = torch.Generator(self._weight_norms.device).manual_seed(SEED)
        self._hook = down_proj.register_forward_pre_hook(self._contribute)

    def _contribute(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        contributions = inputs[0][0].float().abs() * self._weight_norms
        self._roots += contributions.sqrt().sum(dim=0)
        bits = torch.randint(
            2,
            (CHUNK, len(contributions)),
            generator=self._generator,
            device=contributions.device,
            dtype=torch.bfloat16,
        )
        signs = bits * 2 - 1
        self._sketch += torch.mm(signs, contributions.bfloat16(), out_dtype=torch.float32)
        self._signs += signs.sum(dim=1, dtype=torch.float32)

    def finish(self) -> tuple[torch.Tensor, torch.Tensor]:
        self._hook.remove()
        # Each neuron's mean adds to its sums a multiple of the sums of the signs, so without that
        # one of the CHUNK directions k-means groups neurons by their tokens, not their size.
        direction = self._signs / self._signs.norm()
        profiles = self._sketch - direction[:, None] * (direction @ self._sketch)
        return profiles.cpu(), self._roots.cpu()
