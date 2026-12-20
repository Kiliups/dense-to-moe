import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch.nn.functional import linear, mse_loss, normalize

from moe.layer import EXPERT_RANK, Adapter, Moe
from moe.model import chunks
from moe.samples import Sample

LEARNING_RATE = 1e-4


def tune_dflash(*, moe: Moe, adapters: list[Adapter], samples: list[Sample]) -> None:
    config = moe.config
    source = Path(config.draft_model)
    draft = json.loads((source / "config.json").read_text())
    layers = draft["dflash_config"]["target_layer_ids"]
    weights = load_file(source / "model.safetensors")
    projection = weights["fc.weight"].to(moe.model.device)
    hidden, features = projection.shape
    if features != len(layers) * hidden or draft["num_target_layers"] != len(moe.layers):
        raise ValueError("DFlash projection does not match the target decoder")

    @torch.no_grad()
    def context(ids: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        states = moe.model.get_decoder()(
            input_ids=ids, use_cache=False, output_hidden_states=True
        ).hidden_states
        # The first hidden state is the embedding, followed by each decoder output.
        return torch.cat([states[i + 1].to(projection.device) for i in layers], dim=-1)

    down = torch.nn.Linear(features, EXPERT_RANK, bias=False, device=projection.device)
    up = torch.nn.Linear(EXPERT_RANK, hidden, bias=False, device=projection.device)
    torch.nn.init.zeros_(up.weight)
    optimizer = torch.optim.AdamW([down.weight, up.weight], lr=LEARNING_RATE, weight_decay=0)
    left = config.draft_train_tokens
    for _, tokens in samples:
        for ids in chunks(model=moe.model, tokens=tokens[:left]):
            target = linear(context(ids), projection).float()
            with moe.routed(adapters=adapters):
                inputs = context(ids)
            prediction = linear(inputs, projection).float() + up(down(inputs.float()))
            loss = mse_loss(normalize(prediction, dim=-1), normalize(target, dim=-1)) * hidden
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        left -= min(left, len(tokens))
        if not left:
            break

    with torch.no_grad():
        weights["fc.weight"] = (projection.float() + up.weight @ down.weight).to(
            weights["fc.weight"]
        )
    out = config.data / "dflash"
    out.mkdir(exist_ok=True)
    save_file(weights, out / "model.safetensors", metadata={"format": "pt"})
    shutil.copy(source / "config.json", out)
