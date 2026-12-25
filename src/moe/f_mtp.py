import random
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn
from torch.nn.functional import kl_div
from transformers import PreTrainedModel
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5DecoderLayer,
    Qwen3_5RMSNorm,
    Qwen3_5TextRotaryEmbedding,
)

from moe.b_replay import CHUNK, ContributionGram
from moe.c_clustering import find_experts
from moe.d_router import WARMUP_SHARE, Router, routed_layers
from moe.e_distill import LEARNING_RATE, LoraMoe
from moe.error import compute_logits, final_hidden_states
from moe.utils import mark_assistant_tokens
from shared import MoeConfig
from utils.constants import SEED
from utils.log import logger, terminal_progress


class MtpHead(nn.Module):
    """Qwen's multi-token prediction head, which Transformers does not load."""

    def __init__(self, *, model: PreTrainedModel, source: Path) -> None:
        super().__init__()
        text = model.get_decoder().config
        self.rotary = Qwen3_5TextRotaryEmbedding(text)
        with torch.device("meta"):
            self.pre_fc_norm_embedding = Qwen3_5RMSNorm(text.hidden_size, eps=text.rms_norm_eps)
            self.pre_fc_norm_hidden = Qwen3_5RMSNorm(text.hidden_size, eps=text.rms_norm_eps)
            self.fc = nn.Linear(2 * text.hidden_size, text.hidden_size, bias=False)
            attention = text.layer_types.index("full_attention")
            self.layers = nn.ModuleList([Qwen3_5DecoderLayer(text, attention)])
            self.norm = Qwen3_5RMSNorm(text.hidden_size, eps=text.rms_norm_eps)
        weights = {}
        for path in source.glob("*.safetensors"):
            with safe_open(path, "pt") as file:
                names = [name for name in file.keys() if name.startswith("mtp.")]  # noqa: SIM118
                weights |= {name.removeprefix("mtp."): file.get_tensor(name) for name in names}
        self.load_state_dict(weights, assign=True)

    def forward(self, *, hidden: torch.Tensor, next_embeddings: torch.Tensor) -> torch.Tensor:
        inputs = (self.pre_fc_norm_embedding(next_embeddings), self.pre_fc_norm_hidden(hidden))
        combined = self.fc(torch.cat(inputs, dim=-1))[None]
        positions = torch.arange(len(hidden), device=hidden.device)[None]
        output = self.layers[0](combined, position_embeddings=self.rotary(combined, positions))
        return self.norm(output)[0]


def tune_mtp(
    *, model: PreTrainedModel, mlps: nn.ModuleList, samples: list[list[int]], config: MoeConfig
) -> LoraMoe:
    """Turn the head's MLP into an MoE and train it to predict what the MoE says next."""
    device = model.lm_head.weight.device
    with torch.no_grad(), routed_layers(model=model, mlps=mlps):
        hidden = final_hidden_states(model=model, samples=samples, description="MTP inputs")
    marks = mark_assistant_tokens(config=config, samples=samples)
    windows = [
        window
        for tokens, states, written in zip(samples, hidden, marks, strict=True)
        for window in zip(
            torch.tensor(tokens).split(CHUNK),
            states.split(CHUNK),
            written.roll(-1).split(CHUNK),
            strict=True,
        )
        if window[2][1:].any()
    ]
    head = MtpHead(model=model, source=Path(config.model))
    head.to(device).requires_grad_(requires_grad=False)

    layer = head.layers[0]
    recorder = ContributionGram(projection=layer.mlp.down_proj)
    recorder.token_weights = iter(
        torch.where(written[1:], config.assistant_weight, 1.0) for _, _, written in windows
    )
    with torch.no_grad():
        losses = [_compute_kl(model=model, head=head, window=window) for window in windows]
    logger.info("dense MTP head: assistant KL %.4f", torch.stack(losses).mean().item())
    grams, strengths = [recorder.finish()], [recorder.strengths]
    experts = find_experts(grams=grams, strengths=strengths, config=config)[0]

    layer.mlp = LoraMoe(router=Router(mlp=layer.mlp, experts=experts, config=config))
    weights = [weight for weight in layer.mlp.parameters() if weight.requires_grad]
    optimizer = torch.optim.AdamW(weights, lr=LEARNING_RATE)
    steps = config.distill_epochs * len(windows)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, LEARNING_RATE, steps, pct_start=WARMUP_SHARE, cycle_momentum=False
    )
    rng = random.Random(SEED)  # noqa: S311
    with terminal_progress() as progress:
        for epoch in range(1, config.distill_epochs + 1):
            rng.shuffle(windows)
            description = f"MTP epoch {epoch}/{config.distill_epochs}"
            losses = []
            for window in progress.track(windows, description=description):
                loss = _compute_kl(model=model, head=head, window=window)
                loss.backward()
                nn.utils.clip_grad_norm_(weights, max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                schedule.step()
                losses.append(loss.detach())
            logger.info("%s: assistant KL %.4f", description, torch.stack(losses).mean().item())
    return layer.mlp


def _compute_kl(
    *, model: PreTrainedModel, head: MtpHead, window: tuple[torch.Tensor, ...]
) -> torch.Tensor:
    """Compare the head's guess for the token after next with the model's own prediction."""
    tokens, hidden, written = (part.to(model.lm_head.weight.device) for part in window)
    embeddings = model.get_input_embeddings()(tokens[1:]).to(hidden.device)
    draft = head(hidden=hidden[:-1], next_embeddings=embeddings)[written[1:]]
    with torch.no_grad():
        target = compute_logits(model=model, hidden=hidden[1:][written[1:]]).log_softmax(dim=-1)
    guess = compute_logits(model=model, hidden=draft).log_softmax(dim=-1)
    return kl_div(guess, target, reduction="batchmean", log_target=True)
