import math
import random
from collections.abc import Iterable, Iterator
from contextlib import contextmanager

import torch
from rich.progress import Progress
from torch import nn
from torch.nn.functional import linear, pad
from transformers import PreTrainedModel

from moe.b_replay import CHUNK, replay
from moe.c_clustering import SHARED_EXPERT, pair_rounds
from moe.utils import Mlp, SampleSplit, decoder_layers, dense_mlps, weigh_tokens
from shared import MoeConfig
from utils.constants import SEED
from utils.log import logger, terminal_progress

BATCH_SIZE = 256
LEARNING_RATE = 1e-4
WARMUP_SHARE = 0.05
WEIGHT_DECAY = 1e-4
REGROUP_STEPS = 64
WARMUP_STEPS = 4096
COST_DECAY = 0.99


def mlp_activations(*, mlp: Mlp, hidden: torch.Tensor) -> torch.Tensor:
    return mlp.act_fn(mlp.gate_proj(hidden)) * mlp.up_proj(hidden)


class Router(nn.Module):
    experts: torch.Tensor
    error: torch.Tensor
    optimizer: torch.optim.Optimizer
    schedule: torch.optim.lr_scheduler.LRScheduler
    last_swap_step: int  # used by the joint router

    def __init__(self, *, mlp: Mlp, experts: torch.Tensor, config: MoeConfig) -> None:
        super().__init__()
        self.mlp = mlp
        self.active = config.active_experts
        gate = mlp.gate_proj.weight.detach()
        experts = experts.to(gate.device, copy=True)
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

    def gate_neurons(self, *, weights: torch.Tensor) -> torch.Tensor:
        # Shared neurons have index -1 and always receive weight one.
        weights = pad(weights, (0, 1), value=1.0)
        return weights.index_select(-1, self.experts % weights.shape[-1])

    def learn(
        self,
        *,
        activations: torch.Tensor,  # noqa: ARG002  # used by the joint router
        weights: torch.Tensor,  # noqa: ARG002  # used by the joint router
        gates: torch.Tensor,
        overlaps: torch.Tensor,
        loss_scale: torch.Tensor,
    ) -> None:
        # The gradient of the squared error, without a backward pass through the MLP.
        gates.backward(-2 * loss_scale[..., None] * overlaps)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        size = BATCH_SIZE if self.training else hidden.shape[1]
        token_weights = next(self.token_weights).to(hidden.device, non_blocking=True)
        batches = zip(hidden.split(size, dim=1), token_weights.split(size), strict=True)
        outputs = [self.approximate(hidden=batch, token_weights=part) for batch, part in batches]
        return torch.cat(outputs, dim=1)

    @torch.no_grad()
    def approximate(self, *, hidden: torch.Tensor, token_weights: torch.Tensor) -> torch.Tensor:
        activations = mlp_activations(mlp=self.mlp, hidden=hidden)
        target = self.mlp.down_proj(activations).float()
        with torch.set_grad_enabled(self.training):
            weights = self.route(hidden=hidden.detach())
            gates = self.gate_neurons(weights=weights)
        output = self.mlp.down_proj(activations * gates.to(activations.dtype))
        remaining = target - output.float()
        target_energy = target.square().sum(-1).clamp_min(1e-12)
        loss = remaining.square().sum(-1) / target_energy
        if self.training:
            directions = remaining.to(output.dtype) @ self.mlp.down_proj.weight
            self.learn(
                activations=activations,
                weights=weights,
                gates=gates,
                overlaps=activations.float() * directions,
                # Dividing by the batch's total weight would cancel it in batches of one role.
                loss_scale=token_weights / target_energy / loss.numel(),
            )
            self.optimizer.step()
            self.optimizer.zero_grad()
            self.schedule.step()
        # The evaluator passes one column of weights per role to sum their errors separately.
        self.error += loss.sqrt()[0] @ token_weights
        return output


class JointRouter(Router):
    """Also swap neurons between all experts while training when that lowers the layer error."""

    def __init__(self, *, mlp: Mlp, experts: torch.Tensor, config: MoeConfig) -> None:
        super().__init__(mlp=mlp, experts=experts, config=config)
        # Split the shared expert into groups as wide as the others to swap many of its neurons.
        self.group_width = config.expert_width
        groups = len(self.experts) // self.group_width
        self.rounds = pair_rounds(count=groups, device=self.experts.device)
        self.weight_energy = mlp.down_proj.weight.detach().float().square().sum(dim=0)
        self.costs = self.weight_energy.new_zeros(len(self.experts), config.experts + 1)
        self.steps = 0

    def learn(
        self,
        *,
        activations: torch.Tensor,
        weights: torch.Tensor,
        gates: torch.Tensor,
        overlaps: torch.Tensor,
        loss_scale: torch.Tensor,
    ) -> None:
        super().learn(
            activations=activations,
            weights=weights,
            gates=gates,
            overlaps=overlaps,
            loss_scale=loss_scale,
        )
        if self.steps >= self.last_swap_step:
            return
        # Add up how each neuron would change the loss in each expert, compared to being off.
        energies = activations[0].float().square() * self.weight_energy
        # Without the neuron, the remaining error would also contain its current output.
        overlaps = overlaps[0] + energies * gates[0]
        scale = loss_scale[0, :, None]
        # The last column is the shared expert, which index -1 selects.
        weights = pad(weights[0], (0, 1), value=1.0)
        self.costs += (energies * scale).T @ weights.square()
        self.costs -= 2 * (overlaps * scale).T @ weights
        self.steps += 1
        if self.steps % REGROUP_STEPS == 0:
            if self.steps >= WARMUP_STEPS:
                self.swap(*self.rounds[self.steps // REGROUP_STEPS % len(self.rounds)])
            self.costs *= COST_DECAY

    def swap(self, first: torch.Tensor, second: torch.Tensor) -> None:  # noqa: PLR0917
        """Make the best swap in each pair of groups."""
        groups = self.experts.argsort().view(-1, self.group_width)
        left, right = groups[first], groups[second]
        here, there = self.experts[left[:, :1]], self.experts[right[:, :1]]
        left_gain, i = (self.costs[left, here] - self.costs[left, there]).max(dim=1)
        right_gain, j = (self.costs[right, there] - self.costs[right, here]).max(dim=1)
        improved = left_gain + right_gain > 0
        self.experts[left[improved, i[improved]]] = there[improved, 0]
        self.experts[right[improved, j[improved]]] = here[improved, 0]


@contextmanager
def routed_layers(*, model: PreTrainedModel, mlps: Iterable[nn.Module]) -> Iterator[None]:
    layers = decoder_layers(model=model)
    original = [layer.mlp for layer in layers]
    try:
        for layer, mlp in zip(layers, mlps, strict=True):
            layer.mlp = mlp
        yield
    finally:
        for layer, mlp in zip(layers, original, strict=True):
            layer.mlp = mlp


def create_routers(
    *,
    model: PreTrainedModel,
    experts: torch.Tensor,
    config: MoeConfig,
    kind: type[Router] = Router,
) -> list[Router]:
    return [
        kind(mlp=mlp, experts=assignments, config=config)
        for mlp, assignments in zip(dense_mlps(model=model), experts, strict=True)
    ]


@torch.no_grad()
def train_routers(
    *,
    model: PreTrainedModel,
    routers: list[Router],
    samples: dict[SampleSplit, list[list[int]]],
    config: MoeConfig,
) -> None:
    train = samples[SampleSplit.TRAIN]
    steps = config.router_epochs * sum(math.ceil(len(tokens) / BATCH_SIZE) for tokens in train)
    for router in routers:
        router.last_swap_step = steps - math.ceil(steps * config.assignment_freeze_fraction)
        router.optimizer = torch.optim.AdamW(
            [router.weight], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, fused=True
        )
        router.schedule = torch.optim.lr_scheduler.OneCycleLR(
            router.optimizer,
            max_lr=LEARNING_RATE,
            total_steps=steps,
            pct_start=WARMUP_SHARE,
            cycle_momentum=False,
        )
    conversations, validation = (
        list(zip(split, weigh_tokens(config=config, samples=split), strict=True))
        for split in (train, samples[SampleSplit.VALIDATION])
    )
    rng = random.Random(SEED)  # noqa: S311
    best_error, best_epoch, best_routers = math.inf, 0, []
    with routed_layers(model=model, mlps=routers), terminal_progress() as progress:
        for epoch in range(1, config.router_epochs + 1):
            rng.shuffle(conversations)
            description = f"router epoch {epoch}/{config.router_epochs}"
            train_error = _replay_error(
                model=model,
                routers=routers,
                conversations=conversations,
                progress=progress,
                description=description,
            )
            for router in routers:
                router.eval()
            validation_error = _replay_error(
                model=model,
                routers=routers,
                conversations=validation,
                progress=progress,
                description="router validation",
            )
            for router in routers:
                router.train()
            logger.info(
                "%s: weighted mean layer error %.1f%% in training, %.1f%% in validation",
                description,
                100 * train_error,
                100 * validation_error,
            )
            if validation_error < best_error:
                best_error, best_epoch = validation_error, epoch
                best_routers = [
                    (router.weight.clone(), router.experts.clone()) for router in routers
                ]
    logger.info("keeping the routers of epoch %d", best_epoch)
    for router, (weight, experts) in zip(routers, best_routers, strict=True):
        router.weight.copy_(weight)
        router.experts.copy_(experts)


def _replay_error(
    *,
    model: PreTrainedModel,
    routers: list[Router],
    conversations: list[tuple[list[int], torch.Tensor]],
    progress: Progress,
    description: str,
) -> float:
    total = sum(len(tokens) for tokens, _ in conversations)
    bar = progress.add_task(description, total=total)
    for tokens, weights in conversations:
        for router in routers:
            router.token_weights = iter(weights.split(CHUNK))
        for chunk in replay(model=model, tokens=tokens):
            progress.advance(bar, len(chunk))
    total_weight = sum(weights.sum().item() for _, weights in conversations)
    error = sum(router.error.item() for router in routers) / (len(routers) * total_weight)
    for router in routers:
        router.error.zero_()
    return error
