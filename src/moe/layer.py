from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass
from functools import cached_property, partial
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
        self.down = torch.nn.Linear(neurons, RANK, bias=False)
        self.up = torch.nn.Linear(RANK, hidden, bias=False)
        self.scale = torch.nn.Parameter(torch.ones(()))
        self.experts_in = torch.nn.Linear(hidden, EXPERT_RANK, bias=False)
        self.experts_gate = torch.nn.Linear(EXPERT_RANK, neurons, bias=False)
        self.experts_up = torch.nn.Linear(EXPERT_RANK, neurons, bias=False)
        self.experts_scale = torch.nn.Parameter(torch.ones(()))
        for layer in (self.up, self.experts_gate, self.experts_up):
            torch.nn.init.zeros_(layer.weight)

    def set_rank(self, *, rank: int) -> None:
        device = self.router.weight.device
        self.down = torch.nn.Linear(self.down.in_features, rank, bias=False, device=device)
        self.up = torch.nn.Linear(rank, self.up.out_features, bias=False, device=device)
        torch.nn.init.zeros_(self.up.weight)

    def correction_parameters(self) -> list[torch.nn.Parameter]:
        return [p for name, p in self.named_parameters() if not name.startswith("router.")]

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
    activations: torch.Tensor

    def select(self, *, rows: torch.Tensor) -> "Chunk":
        return Chunk(
            inputs=self.inputs[rows],
            gate=self.gate[rows],
            up=self.up[rows],
            activations=self.activations[rows],
        )


class MoeMlp(torch.nn.Module):
    def __init__(
        self,
        *,
        layer: torch.nn.Module,
        assignment: torch.Tensor,
        config: MoeConfig,
        adapter: Adapter | None = None,
    ) -> None:
        super().__init__()
        self.mlp = layer.mlp
        self.adapter = adapter
        self.shared_expert = config.experts
        device = self.mlp.down_proj.weight.device
        self.neuron_experts = (assignment % (self.shared_expert + 1)).to(device)
        self.active = adapter.active if adapter and adapter.active else config.active_experts
        self.reconstruction = config.reconstruction_routing
        self._restore_dense = partial(layer.register_module, "mlp", self.mlp)
        layer.register_module("mlp", self)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.remove()

    def remove(self) -> None:
        self._restore_dense()

    @cached_property
    def weight_norms(self) -> torch.Tensor:
        return self.mlp.down_proj.weight.detach().float().norm(dim=0)

    def chunk(self, *, hidden: torch.Tensor) -> Chunk:
        inputs = hidden[0]
        gate, up = self.mlp.gate_proj(hidden)[0], self.mlp.up_proj(hidden)[0]
        return Chunk(inputs=inputs, gate=gate, up=up, activations=self.mlp.act_fn(gate) * up)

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
        activations = chunk.activations
        if self.adapter:
            gate, up = self.adapter.expert_correction(inputs=chunk.inputs)
            corrected = self.mlp.act_fn(chunk.gate.float() + gate) * (chunk.up.float() + up)
            activations = corrected.to(activations.dtype)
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
def installed[T: MoeMlp](*, mlps: Iterable[T]) -> Iterator[list[T]]:
    with ExitStack() as stack:
        yield [stack.enter_context(mlp) for mlp in mlps]


@dataclass(frozen=True)
class Moe:
    model: PreTrainedModel
    assignments: list[torch.Tensor]
    config: MoeConfig

    @property
    def layers(self) -> list[torch.nn.Module]:
        return list(self.model.model.layers)

    def routed(self, *, adapters: list[Adapter]) -> AbstractContextManager[list[MoeMlp]]:
        return installed(
            mlps=(
                MoeMlp(layer=layer, assignment=assignment, config=self.config, adapter=adapter)
                for layer, assignment, adapter in zip(
                    self.layers, self.assignments, adapters, strict=True
                )
            )
        )
