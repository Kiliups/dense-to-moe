import math
import random
from collections import deque
from collections.abc import Iterator
from contextlib import nullcontext
from functools import partial
from itertools import islice
from typing import Any

import torch
from torch import nn
from torch.autograd.graph import save_on_cpu
from torch.nn.functional import kl_div, nll_loss, pad
from torch.utils.checkpoint import checkpoint
from transformers import DynamicCache, PreTrainedModel

from moe.b_replay import CHUNK
from moe.d_router import WARMUP_SHARE, Router, routed_layers
from moe.error import compute_logits, final_hidden_states
from moe.utils import SampleSplit, mark_assistant_tokens
from shared import MoeConfig
from utils.constants import SEED
from utils.log import logger, terminal_progress

RANK = 256
BATCH = 4  # chunks per step, from different conversations
LOGIT_CHUNK = 512  # the logits of a whole chunk take too much memory
LEARNING_RATE = 1e-4
KL_WEIGHT = 2.0
CE_WEIGHT = 1.0


class LoraLinear(nn.Module):
    def __init__(self, *, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        device = base.weight.device
        self.down = nn.Linear(base.in_features, RANK, bias=False, device=device)
        self.up = nn.Linear(RANK, base.out_features, bias=False, device=device)
        nn.init.zeros_(self.up.weight)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        with torch.autocast(inputs.device.type, dtype=inputs.dtype):
            return self.base(inputs) + self.up(self.down(inputs))


class LoraMoe(nn.Module):
    """Run the routed experts with a trainable low-rank correction of the dense weights."""

    def __init__(self, *, router: Router) -> None:
        super().__init__()
        self.router = router
        self.act_fn = router.mlp.act_fn
        self.gate_proj = LoraLinear(base=router.mlp.gate_proj)
        self.up_proj = LoraLinear(base=router.mlp.up_proj)
        self.down_proj = LoraLinear(base=router.mlp.down_proj)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        if torch.is_grad_enabled():
            return checkpoint(self._run, hidden, use_reentrant=False)
        return self._run(hidden)

    def _run(self, hidden: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        activations = self.act_fn(self.gate_proj(hidden)) * self.up_proj(hidden)
        weights = pad(self.router.route(hidden=hidden), (0, 1), value=1.0)
        # Like the router's gate_neurons, but with a backward pass about ten times as fast.
        gates = weights.index_select(-1, self.router.experts % weights.shape[-1])
        return self.down_proj(activations * gates.to(activations.dtype))


class ChunkCache(DynamicCache):
    """Keep the context of earlier chunks without their gradients."""

    def get_recurrent_state(self, layer_idx: int, state_idx: int = 0) -> torch.Tensor | None:  # noqa: PLR0917
        # The cache overwrites this state in place, but the backward pass still needs the old one.
        state = super().get_recurrent_state(layer_idx, state_idx)
        return None if state is None else state.clone()

    def detach(self) -> None:
        layers: list[Any] = self.layers  # their types do not cover both kinds of layers
        for layer in layers:
            if hasattr(layer, "recurrent_states"):
                layer.conv_states[0].detach_()
                layer.recurrent_states[0].detach_()
            else:
                layer.keys, layer.values = layer.keys.detach(), layer.values.detach()


def distill(
    *,
    model: PreTrainedModel,
    routers: list[Router],
    samples: dict[SampleSplit, list[list[int]]],
    config: MoeConfig,
) -> nn.ModuleList:
    """Train the routers and low-rank corrections on the dense logits and the written tokens."""
    model.requires_grad_(requires_grad=False)
    train, validation = (
        _load_conversations(model=model, samples=samples[split], config=config)
        for split in (SampleSplit.TRAIN, SampleSplit.VALIDATION)
    )
    mlps = nn.ModuleList(LoraMoe(router=router) for router in routers).train()
    gpus = range(torch.cuda.device_count())
    gpu_memory = sum(torch.cuda.mem_get_info(gpu)[1] for gpu in gpus)
    replay = partial(_replay, model=model, offload=2 * model.get_memory_footprint() > gpu_memory)
    weights = {name: weight for name, weight in mlps.named_parameters() if weight.requires_grad}
    chunks = sum(math.ceil(len(tokens) / CHUNK) for tokens, _, _ in train)
    steps = config.distill_epochs * math.ceil(chunks / BATCH)
    optimizer = torch.optim.AdamW(weights.values(), lr=LEARNING_RATE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, LEARNING_RATE, steps, pct_start=WARMUP_SHARE, cycle_momentum=False
    )
    validation_tokens = sum(assistant.sum().item() for _, _, assistant in validation)
    rng = random.Random(SEED)  # noqa: S311
    best_kl, best_weights = math.inf, {}
    with routed_layers(model=model, mlps=mlps), terminal_progress() as progress:
        for epoch in range(1, config.distill_epochs + 1):
            description = f"distillation epoch {epoch}/{config.distill_epochs}"
            rng.shuffle(train)
            replays = (replay(conversation=conversation) for conversation in train)
            losses = progress.track(_take_turns(replays=replays), chunks, description=description)
            for chunk, (kl, ce) in enumerate(losses, start=1):
                ((KL_WEIGHT * kl + CE_WEIGHT * ce) / (BATCH * CHUNK)).backward()
                if chunk % BATCH == 0 or chunk == chunks:
                    nn.utils.clip_grad_norm_(weights.values(), max_norm=1.0)
                    optimizer.step()
                    optimizer.zero_grad()
                    schedule.step()
            with torch.no_grad():
                validation_losses = [
                    chunk_losses
                    for conversation in validation
                    for chunk_losses in replay(conversation=conversation)
                ]
            mean_losses = torch.stack(validation_losses).sum(dim=0) / validation_tokens
            validation_kl, validation_ce = mean_losses.tolist()
            logger.info(
                "%s: assistant KL %.4f and CE %.4f in validation",
                description,
                validation_kl,
                validation_ce,
            )
            if validation_kl < best_kl:
                best_kl = validation_kl
                best_weights = {name: weight.detach().cpu() for name, weight in weights.items()}
    mlps.load_state_dict(best_weights, strict=False)
    torch.save(best_weights, config.data / "distilled.pt")
    return mlps


def _load_conversations(
    *, model: PreTrainedModel, samples: list[list[int]], config: MoeConfig
) -> list[tuple[torch.Tensor, ...]]:
    """Return the tokens, dense hidden states and whether an assistant token comes next."""
    tokens = [torch.tensor(sample) for sample in samples]
    dense = final_hidden_states(model=model, samples=samples, description="dense model")
    marks = mark_assistant_tokens(config=config, samples=samples)
    # The first mark is never set, so the last position does not count.
    return list(zip(tokens, dense, [written.roll(-1) for written in marks], strict=True))


def _take_turns(*, replays: Iterator[Iterator[torch.Tensor]]) -> Iterator[torch.Tensor]:
    """Take one chunk at a time from several conversations and replace the finished ones."""
    active = deque(islice(replays, BATCH))
    while active:
        replay = active.popleft()
        losses = next(replay, None)
        if losses is None:
            active.extend(islice(replays, 1))
        else:
            active.append(replay)
            yield losses


def _replay(
    *, model: PreTrainedModel, conversation: tuple[torch.Tensor, ...], offload: bool
) -> Iterator[torch.Tensor]:
    """Yield the summed KL and CE on the assistant tokens of each chunk."""
    decoder, device = model.get_decoder(), model.lm_head.weight.device
    cache = ChunkCache(config=decoder.config, offloading=offload)
    aligned = (*conversation, conversation[0].roll(-1))
    chunks = zip(*(part.split(CHUNK) for part in aligned), strict=True)
    for tokens, dense, assistant, next_tokens in chunks:
        inputs = tokens[None].to(decoder.device)
        with save_on_cpu(pin_memory=True) if offload else nullcontext():
            output = decoder(input_ids=inputs, cache=cache, use_cache=True)
        cache.detach()
        hidden = output.last_hidden_state[0].to(device)[assistant.to(device)]
        dense_hidden = dense[assistant].to(device)
        written = next_tokens[assistant].to(device)
        parts = zip(
            *(part.split(LOGIT_CHUNK) for part in (hidden, dense_hidden, written)), strict=True
        )
        # Checkpointing computes the logits again in the backward pass instead of storing them.
        losses = [
            checkpoint(
                _sum_losses, model=model, hidden=moe, dense=target, written=ids, use_reentrant=False
            )
            for moe, target, ids in parts
        ]
        yield torch.stack(losses).sum(dim=0)


def _sum_losses(
    *, model: PreTrainedModel, hidden: torch.Tensor, dense: torch.Tensor, written: torch.Tensor
) -> torch.Tensor:
    dense_log = compute_logits(model=model, hidden=dense).log_softmax(dim=-1)
    moe_log = compute_logits(model=model, hidden=hidden).log_softmax(dim=-1)
    kl = kl_div(moe_log, dense_log, reduction="sum", log_target=True)
    return torch.stack([kl, nll_loss(moe_log, written, reduction="sum")])
