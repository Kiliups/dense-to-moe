from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from functools import cached_property
from typing import Self, override

import torch
from torch.nn.functional import linear, normalize, pad
from transformers import PreTrainedModel

from shared import MoeConfig

RANK = 512
EXPERT_RANK = 128


def route(
    *, scores: torch.Tensor, active: int, weighted: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """Learned weights sum to k. The perfect router gives each chosen expert weight one."""
    values, chosen = scores.topk(active)
    weights = values.softmax(-1) * active if weighted else torch.ones_like(values)
    return chosen, torch.zeros_like(scores).scatter_(-1, chosen, weights)


def alignment(
    *, activations: torch.Tensor, weight: torch.Tensor, target: torch.Tensor
) -> torch.Tensor:
    direction = normalize(target.float(), dim=-1)
    return activations.float() * (direction.to(weight.dtype) @ weight).float()


class Adapter(torch.nn.Module):
    def __init__(self, *, hidden: int, neurons: int, experts: int) -> None:
        super().__init__()
        self.active: int | None = None
        self.router = torch.nn.Linear(hidden, experts, bias=False)
        self.neurons = neurons
        self.set_rank(rank=RANK)
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.experts_scale = torch.nn.Parameter(torch.ones(()))

    def set_rank(self, *, rank: int, expert_rank: int = EXPERT_RANK) -> None:
        hidden, neurons = self.router.in_features, self.neurons
        with self.router.weight.device:
            self.down = torch.nn.Linear(neurons, rank, bias=False)
            self.up = torch.nn.Linear(rank, hidden, bias=False)
            self.experts_in = torch.nn.Linear(hidden, expert_rank, bias=False)
            self.experts_gate = torch.nn.Linear(expert_rank, neurons, bias=False)
            self.experts_up = torch.nn.Linear(expert_rank, neurons, bias=False)
        for layer in (self.up, self.experts_gate, self.experts_up):
            torch.nn.init.zeros_(layer.weight)

    def correction_parameters(self) -> list[torch.nn.Parameter]:
        return [p for p in self.parameters() if p is not self.router.weight]

    def correction(self, *, activations: torch.Tensor) -> torch.Tensor:
        return self.scale * self.up(self.down(activations.float()))

    def expert_correction(self, *, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        trunk = self.experts_scale * self.experts_in(inputs.float())
        return self.experts_gate(trunk), self.experts_up(trunk)


@dataclass(frozen=True)
class Chunk:
    inputs: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    act_fn: torch.nn.Module

    @cached_property
    def activations(self) -> torch.Tensor:
        return self.act_fn(self.gate) * self.up

    def select(self, *, rows: torch.Tensor) -> "Chunk":
        return Chunk(
            inputs=self.inputs[rows],
            gate=self.gate[rows],
            up=self.up[rows],
            act_fn=self.act_fn,
        )


@dataclass(frozen=True)
class Layer:
    decoder: torch.nn.Module
    assignment: torch.Tensor
    config: MoeConfig


class MoeMlp(torch.nn.Module):
    def __init__(self, *, layer: Layer, adapter: Adapter | None = None) -> None:
        super().__init__()
        self.layer = layer
        self.mlp = layer.decoder.mlp
        self.adapter = adapter
        self.shared_expert = layer.config.experts
        device = self.mlp.down_proj.weight.device
        # Shared neurons (-1) map to the last expert, which every token keeps.
        self.neuron_experts = (layer.assignment % (self.shared_expert + 1)).to(device)
        self.active = adapter.active if adapter and adapter.active else layer.config.active_experts
        self.reconstruction = layer.config.reconstruction_routing

    @contextmanager
    def installed(self) -> Iterator[Self]:
        self.layer.decoder.mlp = self
        try:
            yield self
        finally:
            self.layer.decoder.mlp = self.mlp

    @cached_property
    def weight_norms(self) -> torch.Tensor:
        return self.mlp.down_proj.weight.detach().float().norm(dim=0)

    def chunk(self, *, hidden: torch.Tensor) -> Chunk:
        inputs = hidden[0]
        gate, up = self.mlp.gate_proj(hidden)[0], self.mlp.up_proj(hidden)[0]
        return Chunk(inputs=inputs, gate=gate, up=up, act_fn=self.mlp.act_fn)

    def scores(self, *, activations: torch.Tensor) -> torch.Tensor:
        if self.reconstruction:
            weight = self.mlp.down_proj.weight.detach()
            routed = activations.masked_fill(self.neuron_experts == self.shared_expert, 0)
            target = linear(routed, weight)
            contributions = alignment(activations=routed, weight=weight, target=target)
        else:
            contributions = activations.float().abs() * self.weight_norms
        scores = contributions.new_zeros(len(contributions), self.shared_expert + 1)
        return scores.index_add_(1, self.neuron_experts, contributions)[:, :-1]

    def choose(self, *, chunk: Chunk) -> tuple[torch.Tensor, torch.Tensor]:
        if self.adapter:
            return route(scores=self.adapter.router(chunk.inputs.float()), active=self.active)
        scores = self.scores(activations=chunk.activations)
        return route(scores=scores, active=self.active, weighted=False)

    def moe(self, *, chunk: Chunk, weights: torch.Tensor) -> torch.Tensor:
        if self.adapter:
            gate, up = self.adapter.expert_correction(inputs=chunk.inputs)
            corrected = self.mlp.act_fn(chunk.gate.float() + gate) * (chunk.up.float() + up)
            activations = corrected.to(chunk.gate.dtype)
        else:
            activations = chunk.activations
        return self.project(activations=activations, weights=weights)

    def project(self, *, activations: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        expert_weights = pad(weights, (0, 1), value=1.0)
        kept = activations * expert_weights[:, self.neuron_experts].to(activations.dtype)
        output = self.mlp.down_proj(kept).float()
        return output + self.adapter.correction(activations=kept) if self.adapter else output

    @override
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        chunk = self.chunk(hidden=hidden)
        _, weights = self.choose(chunk=chunk)
        return self.moe(chunk=chunk, weights=weights).to(hidden.dtype)[None]


@contextmanager
def install_all(*, mlps: Iterable[MoeMlp]) -> Iterator[None]:
    with ExitStack() as stack:
        for mlp in mlps:
            stack.enter_context(mlp.installed())
        yield


@dataclass(frozen=True)
class Moe:
    model: PreTrainedModel
    assignments: list[torch.Tensor]
    config: MoeConfig

    @property
    def layers(self) -> list[Layer]:
        decoders = self.model.model.layers
        return [
            Layer(decoder=decoder, assignment=assignment, config=self.config)
            for decoder, assignment in zip(decoders, self.assignments, strict=True)
        ]

    def routed(self, *, adapters: list[Adapter]) -> AbstractContextManager[None]:
        return install_all(
            mlps=(
                MoeMlp(layer=layer, adapter=adapter)
                for layer, adapter in zip(self.layers, adapters, strict=True)
            )
        )
