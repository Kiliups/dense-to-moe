from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Qwen3_5TextConfig
from transformers.masking_utils import create_causal_mask
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

from moe.cluster import cluster
from moe.quant.layer import merge
from moe.replay import LayerProfile
from moe.shared import Adapter, calibration_samples, checkpoint_files, load_model
from moe.training.distill import WINDOW, routed_layers
from moe.training.layer import LayerTrainer
from moe.training.router import RouterTrainer
from shared import MoeConfig
from utils.log import logger


class _Head(torch.nn.Module):
    """The single full-attention MTP layer that transformers skips when loading Qwen3.5."""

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

    def project(self, *, embeddings: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        # vLLM pairs the next token's embedding with the previous token's final hidden state.
        inputs = self.pre_fc_norm_embedding(embeddings), self.pre_fc_norm_hidden(hidden)
        return self.fc(torch.cat(inputs, dim=-1))


@torch.no_grad()
def tune_mtp(
    *, assignments: list[torch.Tensor], adapters: list[Adapter], config: MoeConfig
) -> dict[str, torch.Tensor]:
    """Fit the draft layer to its dense output on the tuned MoE's hidden states."""
    model = load_model(config=config).requires_grad_(requires_grad=False)
    device = model.lm_head.weight.device
    head = _Head(text=model.model.config, source=Path(config.model))
    head.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(requires_grad=False)
    layer = head.layers[0]
    routed = routed_layers(model=model, assignments=assignments, adapters=adapters, config=config)
    # Cache only the projected inputs on the CPU so each epoch runs just the draft layer.
    samples = []
    windows = []
    for task, tokens in calibration_samples(config=config):
        for start in range(0, len(tokens) - 1, WINDOW):
            window = tokens[start : start + WINDOW + 1]
            ids = torch.tensor([window], device=model.device)
            hidden = model.model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state
            embeddings = model.model.embed_tokens(ids[:, 1:])
            windows.append(
                head.project(embeddings=embeddings.to(device), hidden=hidden.to(device)).cpu()
            )
            samples.append((task, window[1:]))
    for block in routed:
        block.remove()
    rotary = model.model.rotary_emb.to(device)
    del model, routed

    def replay(*, trainer: LayerTrainer | None = None) -> None:
        for window in windows:
            inputs = window.to(device)
            positions = torch.arange(inputs.shape[1], device=device)[None]
            embeddings = rotary(inputs, positions)
            mask = create_causal_mask(
                config=rotary.config,
                inputs_embeds=inputs,
                attention_mask=None,
                past_key_values=None,
                position_ids=positions,
            )
            if trainer:
                trainer.dense = True
                layer(inputs, position_embeddings=embeddings, attention_mask=mask)
                trainer.dense = False
            layer(inputs, position_embeddings=embeddings, attention_mask=mask)

    profile = LayerProfile(mlp=layer.mlp, reconstruction=config.reconstruction_routing)
    replay()
    (assignment,) = cluster(layers=[profile.finish()], config=config)
    router = RouterTrainer(layer=layer, assignment=assignment, config=config, samples=samples)
    for epoch in range(1, config.router_epochs + 1):
        replay()
        logger.info(
            f"MTP router epoch {epoch}/{config.router_epochs}: error {router.epoch_error():.1%}"
        )
    router.remove()
    adapter = router.tuned.requires_grad_(requires_grad=False)
    if config.layer_epochs:
        trainer = LayerTrainer(
            layer=layer, assignment=assignment, adapter=adapter, config=config, samples=samples
        )
        for epoch in range(1, config.layer_epochs + 1):
            replay(trainer=trainer)
            logger.info(
                f"MTP correction epoch {epoch}/{config.layer_epochs}: {trainer.epoch_error():.1%}"
            )
        trainer.remove()
        trainer.freeze()
    merge(mlp=layer.mlp, assignment=assignment, adapter=adapter, experts=config.experts)
    return layer.mlp.cpu().state_dict() | {"gate.weight": adapter.router.weight.cpu().bfloat16()}
