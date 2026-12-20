from functools import partial
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import PreTrainedModel, Qwen3_5TextConfig
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

from moe.distill import WINDOW
from moe.experts import NeuronProfile, cluster
from moe.layer import Adapter, Moe
from moe.merge import merge
from moe.samples import Sample
from moe.storage import checkpoint_files
from moe.trainers import CorrectionTrainer, RouterTrainer, optimizer_steps
from utils.log import logger


class _Head(torch.nn.Module):
    def __init__(self, *, text: Qwen3_5TextConfig, source: Path) -> None:
        super().__init__()
        hidden = text.hidden_size
        with torch.device("meta"):
            self.pre_fc_norm_embedding = Qwen3_5RMSNorm(hidden, eps=text.rms_norm_eps)
            self.pre_fc_norm_hidden = Qwen3_5RMSNorm(hidden, eps=text.rms_norm_eps)
            self.fc = torch.nn.Linear(2 * hidden, hidden, bias=False)
            index = text.layer_types.index("full_attention")
            self.layers = torch.nn.ModuleList([Qwen3_5DecoderLayer(text, layer_idx=index)])
            self.norm = Qwen3_5RMSNorm(hidden, eps=text.rms_norm_eps)
        weights = {}
        for path in checkpoint_files(source=source, prefix="mtp."):
            with safe_open(path, "pt") as file:
                for name in file.keys():  # noqa: SIM118
                    if name.startswith("mtp."):
                        weights[name.removeprefix("mtp.")] = file.get_tensor(name)
        self.load_state_dict(weights, assign=True)

    def draft_input(self, *, model: PreTrainedModel, tokens: list[int]) -> torch.Tensor:
        ids = torch.tensor([tokens], device=model.device)
        previous_hidden = model.model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state
        next_embeddings = model.model.embed_tokens(ids[:, 1:])
        device = self.fc.weight.device
        inputs = (
            self.pre_fc_norm_embedding(next_embeddings.to(device)),
            self.pre_fc_norm_hidden(previous_hidden.to(device)),
        )
        return self.fc(torch.cat(inputs, dim=-1)).cpu()


@torch.no_grad()
def tune_mtp(
    *, moe: Moe, adapters: list[Adapter], samples: list[Sample]
) -> dict[str, torch.Tensor]:
    model, config = moe.model, moe.config
    device = model.lm_head.weight.device
    head = _Head(text=model.model.config, source=Path(config.model))
    head.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(requires_grad=False)
    layer = head.layers[0]
    with moe.routed(adapters=adapters):
        inputs = [
            head.draft_input(model=model, tokens=tokens[start : start + WINDOW + 1])
            for _, tokens in samples
            for start in range(0, len(tokens) - 1, WINDOW)
        ]
    rotary = model.model.rotary_emb.to(device)

    def replay(*, trainer: CorrectionTrainer | None = None) -> None:
        for window in inputs:
            hidden = window.to(device)
            positions = torch.arange(hidden.shape[1], device=device)[None]
            mask = create_causal_mask(
                config=rotary.config,
                inputs_embeds=hidden,
                attention_mask=None,
                past_key_values=None,
                position_ids=positions,
            )
            run = partial(
                layer, hidden, position_embeddings=rotary(hidden, positions), attention_mask=mask
            )
            if trainer:
                trainer.dense = True
                run()
                trainer.dense = False
            run()

    profile = NeuronProfile(mlp=layer.mlp, reconstruction=config.reconstruction_routing)
    replay()
    (assignment,) = cluster(profiles=[profile.finish()], config=config)
    lengths = [window.shape[1] for window in inputs]
    with RouterTrainer(
        layer=layer,
        assignment=assignment,
        config=config,
        steps=optimizer_steps(epochs=config.router_epochs, lengths=lengths),
    ) as router:
        for epoch in range(1, config.router_epochs + 1):
            replay()
            logger.info(
                f"MTP router epoch {epoch}/{config.router_epochs}: error {router.epoch_error():.1%}"
            )
    adapter = router.tuned.requires_grad_(requires_grad=False)
    if config.layer_epochs:
        with CorrectionTrainer(
            layer=layer,
            assignment=assignment,
            config=config,
            adapter=adapter,
            steps=optimizer_steps(epochs=config.layer_epochs, lengths=lengths),
        ) as trainer:
            for epoch in range(1, config.layer_epochs + 1):
                replay(trainer=trainer)
                logger.info(
                    f"MTP correction epoch {epoch}/{config.layer_epochs}: "
                    f"{trainer.epoch_error():.1%}"
                )
    merge(mlp=layer.mlp, assignment=assignment, adapter=adapter, experts=config.experts)
    return layer.mlp.cpu().state_dict() | {"gate.weight": adapter.router.weight.cpu().bfloat16()}
