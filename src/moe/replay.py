from typing import cast

import torch
from transformers import PreTrainedModel

from moe.shared import CHUNK, calibration_samples, feed
from moe.shared.layer import alignment
from shared import MoeConfig
from utils import SEED


def replay(*, model: PreTrainedModel, config: MoeConfig) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Return per layer the CHUNK x neurons sketch of the centered contributions and each
    neuron's sum of the square roots of its contributions."""
    layers = [
        LayerProfile(mlp=layer.mlp, reconstruction=config.reconstruction_routing)
        for layer in model.model.layers
    ]
    feed(model=model, samples=calibration_samples(config=config), description="replaying")
    return [layer.finish() for layer in layers]


class LayerProfile:
    """Sketch signed output alignment for clustering and magnitude for shared selection."""

    def __init__(self, *, mlp: torch.nn.Module, reconstruction: bool) -> None:
        down_proj = cast("torch.nn.Linear", mlp.down_proj)
        self._reconstruction = reconstruction
        # Otherwise autograd retains every FP32 projection for the lifetime of replay.
        self._weight_norms = down_proj.weight.detach().float().norm(dim=0)
        # A contribution x on a share p of the tokens adds up to p·√x, so the most shared neurons
        # contribute on many tokens, not only much.
        self._roots = torch.zeros_like(self._weight_norms)
        self._sketch = self._weight_norms.new_zeros(CHUNK, len(self._weight_norms))
        self._signs = self._weight_norms.new_zeros(CHUNK)
        self._generator = torch.Generator(self._weight_norms.device).manual_seed(SEED)
        self._hook = down_proj.register_forward_hook(self._contribute)

    def _contribute(  # noqa: PLR0917
        self, down: torch.nn.Linear, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        contributions = inputs[0][0].float().abs() * self._weight_norms
        self._roots += contributions.sqrt().sum(dim=0)
        if self._reconstruction:
            contributions = alignment(
                activations=inputs[0][0], weight=down.weight, target=output[0]
            )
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
