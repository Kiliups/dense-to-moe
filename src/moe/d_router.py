import math
import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
from rich.progress import Progress
from torch import nn
from torch.nn.functional import linear, pad
from transformers import PreTrainedModel

from moe.b_replay import CHUNK, replay
from moe.c_clustering import SHARED_EXPERT, group_members
from moe.utils import SampleSplit, weigh_tokens
from shared import MoeConfig
from utils import SEED
from utils.log import logger, terminal_progress

BATCH_SIZE = 256
LEARNING_RATE = 1e-4
WARMUP_SHARE = 0.05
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
        self.group_neurons()

    def route(self, *, hidden: torch.Tensor) -> torch.Tensor:
        logits = linear(hidden.float(), self.weight)
        values, chosen = logits.detach().topk(self.active)
        hard = torch.zeros_like(logits).scatter_(-1, chosen, values.softmax(-1) * self.active)
        if not self.training:
            return hard

        # Use the top k in the forward pass and all experts in the backward pass.
        soft = logits.softmax(-1) * self.active
        return hard + (soft - soft.detach())

    def group_neurons(self) -> None:
        """Store how much the output weights overlap within each expert."""
        self.members = group_members(experts=self.experts, count=len(self.weight))
        output_weights = self.mlp.down_proj.weight.detach().float().T[self.members]
        self.neuron_overlaps = output_weights @ output_weights.mT

    def gate_neurons(self, *, weights: torch.Tensor) -> torch.Tensor:
        # Shared neurons have index -1 and always receive weight one.
        return pad(weights, (0, 1), value=1.0)[..., self.experts]

    @torch.enable_grad()
    def learn(
        self,
        *,
        activations: torch.Tensor,
        weights: torch.Tensor,
        remaining: torch.Tensor,
        loss_scale: torch.Tensor,
    ) -> None:
        """Teach each score how switching its expert on or off would change the error."""
        expert_activations = activations[0][:, self.members].float().transpose(0, 1)
        energies = (expert_activations @ self.neuron_overlaps * expert_activations).sum(-1).T
        # The gradient alone misses each expert's own energy. With it, active experts learn from
        # being switched off and the others from joining with weight one.
        own = torch.where(weights > 0, weights, -1.0).detach() * energies
        squared_error = remaining.square().sum(-1)
        # Release this layer's graph before replaying the next layer.
        (loss_scale * (squared_error - (own * weights).sum(-1))).sum().backward()

    @torch.no_grad()
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        activations = mlp_activations(mlp=self.mlp, hidden=hidden)
        target = self.mlp.down_proj(activations).float()
        with torch.set_grad_enabled(self.training):
            weights = self.route(hidden=hidden.detach())
            gates = self.gate_neurons(weights=weights)
            output = linear(
                activations * gates.to(activations.dtype), self.mlp.down_proj.weight.detach()
            )
            remaining = target - output.float()
        target_energy = target.square().sum(-1).clamp_min(1e-12)
        loss = remaining.square().sum(-1) / target_energy
        token_weights = next(self.token_weights).to(loss.device)
        if self.training:
            self.learn(
                activations=activations,
                weights=weights,
                remaining=remaining,
                # Dividing by the batch's total weight would cancel it in batches of one role.
                loss_scale=token_weights / target_energy / loss.numel(),
            )
        # The evaluator passes one column of weights per role to sum their errors separately.
        self.error += loss.sqrt()[0] @ token_weights
        return output.detach()


@contextmanager
def routed_layers(*, model: PreTrainedModel, mlps: Sequence[nn.Module]) -> Iterator[None]:
    layers = model.get_decoder().layers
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
        kind(mlp=layer.mlp, experts=assignments, config=config)
        for layer, assignments in zip(model.get_decoder().layers, experts, strict=True)
    ]


@torch.no_grad()
def train_routers(
    *,
    model: PreTrainedModel,
    routers: list[Router],
    samples: dict[SampleSplit, list[list[int]]],
    config: MoeConfig,
) -> None:
    optimizer = torch.optim.AdamW(
        [router.weight for router in routers], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    train = samples[SampleSplit.TRAIN]
    steps = config.router_epochs * sum(math.ceil(len(tokens) / BATCH_SIZE) for tokens in train)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=LEARNING_RATE,
        total_steps=steps,
        pct_start=WARMUP_SHARE,
        cycle_momentum=False,
    )
    total = sum(map(len, train))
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
            bar = progress.add_task(description, total=total)
            for tokens, weights in conversations:
                for router in routers:
                    router.token_weights = iter(weights.split(BATCH_SIZE))
                for chunk in replay(model=model, tokens=tokens, chunk_size=BATCH_SIZE):
                    optimizer.step()
                    optimizer.zero_grad()
                    schedule.step()
                    progress.advance(bar, len(chunk))
            train_error = _mean_layer_error(routers=routers, conversations=conversations)
            validation_error = _validate(
                model=model, routers=routers, conversations=validation, progress=progress
            )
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


def _validate(
    *,
    model: PreTrainedModel,
    routers: list[Router],
    conversations: list[tuple[list[int], torch.Tensor]],
    progress: Progress,
) -> float:
    for router in routers:
        router.eval()
    total = sum(len(tokens) for tokens, _ in conversations)
    bar = progress.add_task("router validation", total=total)
    for tokens, weights in conversations:
        for router in routers:
            router.token_weights = iter(weights.split(CHUNK))
        for chunk in replay(model=model, tokens=tokens):
            progress.advance(bar, len(chunk))
    for router in routers:
        router.train()
    return _mean_layer_error(routers=routers, conversations=conversations)


def _mean_layer_error(
    *, routers: list[Router], conversations: list[tuple[list[int], torch.Tensor]]
) -> float:
    total_weight = sum(weights.sum().item() for _, weights in conversations)
    error = sum(router.error.item() for router in routers) / (len(routers) * total_weight)
    for router in routers:
        router.error.zero_()
    return error
