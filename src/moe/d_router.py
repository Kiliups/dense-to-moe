import math
import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn.functional import linear, pad
from transformers import PreTrainedModel

from moe.b_replay import replay
from moe.c_clustering import SHARED_EXPERT
from moe.utils import weigh_tokens
from shared import MoeConfig
from utils import SEED
from utils.log import logger, terminal_progress

BATCH_SIZE = 256
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-4


def mlp_activations(*, mlp: nn.Module, hidden: torch.Tensor) -> torch.Tensor:
    return mlp.act_fn(mlp.gate_proj(hidden)) * mlp.up_proj(hidden)


class Router(nn.Module):
    def __init__(self, *, mlp: nn.Module, experts: torch.Tensor, config: MoeConfig) -> None:
        super().__init__()
        self.mlp = mlp
        self.active = config.active_experts
        gate = mlp.gate_proj.weight.detach()
        experts = experts.to(gate.device)
        self.register_buffer("experts", experts)
        self.register_buffer("error", torch.zeros((), device=gate.device))
        self.token_weights: Iterator[torch.Tensor] = iter(())

        # Start each expert at the mean of its neurons' gate weights.
        routed = experts != SHARED_EXPERT
        weight = gate.new_zeros(config.experts, gate.shape[1], dtype=torch.float32)
        weight.index_add_(0, experts[routed], gate[routed].float())
        self.weight = nn.Parameter(weight / config.expert_width)

    def route(self, *, hidden: torch.Tensor) -> torch.Tensor:
        logits = linear(hidden.float(), self.weight)
        values, chosen = logits.detach().topk(self.active)
        hard = torch.zeros_like(logits).scatter_(-1, chosen, values.softmax(-1) * self.active)
        if not self.training:
            return hard

        # Use the top k in the forward pass and all experts in the backward pass.
        soft = logits.softmax(-1) * self.active
        return hard + (soft - soft.detach())

    @torch.no_grad()
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        activations = mlp_activations(mlp=self.mlp, hidden=hidden)
        target = self.mlp.down_proj(activations).float()
        with torch.set_grad_enabled(self.training):
            weights = self.route(hidden=hidden.detach())
            # Shared neurons have index -1 and always receive weight one.
            gates = pad(weights, (0, 1), value=1.0)[..., self.experts]
            output = linear(
                activations * gates.to(activations.dtype), self.mlp.down_proj.weight.detach()
            )
            squared_error = (output.float() - target).square().sum(-1)
            loss = squared_error / target.square().sum(-1).clamp_min(1e-12)
            if self.training:
                # Release this layer's graph before replaying the next layer.
                # Dividing by the batch's total weight would cancel it in batches of one role.
                (next(self.token_weights).to(loss.device) * loss).mean().backward()
        self.error += loss.detach().sqrt().sum()
        return output.detach()


@contextmanager
def routed_layers(*, model: PreTrainedModel, mlps: Sequence[nn.Module]) -> Iterator[None]:
    layers = model.model.layers
    original = [layer.mlp for layer in layers]
    try:
        for layer, mlp in zip(layers, mlps, strict=True):
            layer.mlp = mlp
        yield
    finally:
        for layer, mlp in zip(layers, original, strict=True):
            layer.mlp = mlp


def create_routers(
    *, model: PreTrainedModel, experts: torch.Tensor, config: MoeConfig
) -> list[Router]:
    return [
        Router(mlp=layer.mlp, experts=assignments, config=config)
        for layer, assignments in zip(model.model.layers, experts, strict=True)
    ]


@torch.no_grad()
def train_routers(
    *, model: PreTrainedModel, routers: list[Router], samples: list[list[int]], config: MoeConfig
) -> None:
    optimizer = torch.optim.AdamW(
        [router.weight for router in routers], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    steps = config.router_epochs * sum(math.ceil(len(tokens) / BATCH_SIZE) for tokens in samples)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
    total = sum(map(len, samples))
    conversations = list(zip(samples, weigh_tokens(config=config, samples=samples), strict=True))
    rng = random.Random(SEED)  # noqa: S311
    with routed_layers(model=model, mlps=routers), terminal_progress() as progress:
        for epoch in range(1, config.router_epochs + 1):
            rng.shuffle(conversations)
            description = f"router epoch {epoch}/{config.router_epochs}"
            bar = progress.add_task(description, total=total)
            for tokens, weights in conversations:
                for router in routers:
                    router.token_weights = iter(weights.split(BATCH_SIZE))
                for chunk in replay(model=model, tokens=tokens, chunk_size=BATCH_SIZE):
                    optimizer.step()
                    optimizer.zero_grad()
                    schedule.step()
                    progress.advance(bar, len(chunk))
            error = sum(router.error.item() for router in routers) / (len(routers) * total)
            logger.info("%s: mean layer error %.1f%%", description, 100 * error)
            for router in routers:
                router.error.zero_()
