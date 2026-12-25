import json
import shutil
from pathlib import Path

import torch
from compressed_tensors import PackedQuantizationCompressor
from compressed_tensors.offload import dispatch_model
from compressed_tensors.quantization import QuantizationArgs, QuantizationConfig, QuantizationScheme
from huggingface_hub import save_torch_state_dict
from llmcompressor import oneshot
from llmcompressor.modifiers.gptq import GPTQModifier
from safetensors.torch import load_file
from torch import nn
from torch.fx import _symbolic_trace
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedModel

from moe.d_router import routed_layers
from moe.e_distill import LoraMoe
from shared import MoeConfig
from shared.architecture import QWEN
from utils.log import logger

PREFIX = "model.language_model"
MTP = "mtp.layers.0.mlp"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
GROUP_SIZE = 64
WINDOW = 8192
SCHEME = QuantizationScheme(
    targets=["Linear"],
    weights=QuantizationArgs(num_bits=4, strategy="group", group_size=GROUP_SIZE, symmetric=True),
)
INT4 = QuantizationConfig(
    config_groups={"group_0": SCHEME},
    ignore=["lm_head", "re:.*in_proj_[ab]$", "re:.*vis(ual|ion).*", "re:.*mtp.*"],
    format="pack-quantized",
    quantization_status="compressed",
)


def quantize(*, model: PreTrainedModel, mlps: nn.ModuleList, samples: list[list[int]]) -> None:
    """Merge the LoRA and round the weights to INT4 in place."""
    for mlp in mlps:
        _merge_lora(mlp=mlp)
    windows = [
        {"input_ids": window[None]}
        for tokens in samples
        for window in torch.tensor(tokens).split(WINDOW)
    ]
    recipe = GPTQModifier(config_groups=INT4.config_groups, ignore=INT4.ignore)
    with routed_layers(model=model, mlps=mlps):
        oneshot(
            model=model,
            tokenizer=AutoTokenizer.from_pretrained(model.name_or_path),
            dataset=DataLoader(windows, batch_size=None),
            recipe=recipe,
            clear_sparse_session=True,
        )
        _symbolic_trace._wrapped_fns_to_patch.clear()  # noqa: SLF001
        dispatch_model(model)


@torch.no_grad()
def export(
    *, model: PreTrainedModel, mlps: nn.ModuleList, mtp: LoraMoe | None, config: MoeConfig
) -> None:
    source, out = Path(config.model), config.data / "model"
    shutil.copytree(source, out, ignore=shutil.ignore_patterns("*.safetensors*"))
    tensors = {}
    for path in source.glob("*.safetensors"):
        tensors |= load_file(path)
    moes = {f"{PREFIX}.layers.{index}.mlp": mlp for index, mlp in enumerate(mlps)}
    modules = {
        f"{PREFIX}.{name}": module
        for name, module in model.get_decoder().named_modules()
        if hasattr(module, "weight_scale")
    }
    if mtp:
        _merge_lora(mlp=mtp)
        moes[MTP] = mtp
        modules |= {f"{MTP}.{name}": getattr(mtp, name) for name in PROJECTIONS}
    for name, mlp in moes.items():
        router = mlp.router.weight.bfloat16().cpu()
        tensors[f"{name}.gate.weight"] = router
        tensors[f"{name}.shared_expert_gate.weight"] = torch.zeros_like(router[:1])
    for name, module in modules.items():
        del tensors[f"{name}.weight"]
        for part, values in _split_experts(name=name, module=module, config=config).items():
            packed = values
            if "weight_scale" in values:
                packed = PackedQuantizationCompressor.compress(values, SCHEME)
            tensors |= {f"{part}.{key}": value.cpu() for key, value in packed.items()}
    save_torch_state_dict(tensors, out)
    _write_config(path=out / "config.json", config=config)
    logger.info("exported the INT4 MoE to %s", out)


def _split_experts(
    *, name: str, module: nn.Module, config: MoeConfig
) -> dict[str, dict[str, torch.Tensor]]:
    keys = [key for key in ("weight", "weight_scale") if hasattr(module, key)]
    if ".mlp." not in name:
        return {name: {key: getattr(module, key) for key in keys}}
    parent, projection = name.rsplit(".", 1)
    down = projection == "down_proj"
    experts = [f"{parent}.experts.{index}.{projection}" for index in range(config.experts)]
    experts.append(f"{parent}.shared_expert.{projection}")
    # vLLM's router weights sum to one, and its zero gate halves the shared expert.
    factors = [config.active_experts] * config.experts + [2] if down else [1] * len(experts)
    parts = {expert: {} for expert in experts}
    for key in keys:
        values = getattr(module, key)
        width = config.expert_width // (GROUP_SIZE if down and key == "weight_scale" else 1)
        routed = config.experts * width
        sizes = [width] * config.experts + [values.shape[int(down)] - routed]
        pieces = values.split(sizes, int(down))
        for expert, piece, factor in zip(experts, pieces, factors, strict=True):
            parts[expert][key] = piece * factor
    return parts


def _write_config(*, path: Path, config: MoeConfig) -> None:
    model = json.loads(path.read_text())
    text = model["text_config"]
    routed_neurons = config.experts * config.expert_width
    text |= {
        "num_experts": config.experts,
        "num_experts_per_tok": config.active_experts,
        "moe_intermediate_size": config.expert_width,
        "shared_expert_intermediate_size": text["intermediate_size"] - routed_neurons,
    }
    if config.architecture is QWEN:
        model |= {
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "model_type": "qwen3_5_moe",
        }
        model["vision_config"]["model_type"] = "qwen3_5_moe_vision"
        text["model_type"] = "qwen3_5_moe_text"
    else:
        model["architectures"] = ["MuseGlimmerMoeForConditionalGeneration"]
        text["hidden_act"] = "silu"
    model["quantization_config"] = INT4.model_dump(mode="json", exclude_none=True)
    path.write_text(json.dumps(model, indent=2))


@torch.no_grad()
def _merge_lora(*, mlp: LoraMoe) -> None:
    """Sort the merged neurons by expert, with the shared ones last."""
    router = mlp.router
    order = (router.experts % (len(router.weight) + 1)).argsort()
    router.experts = router.experts[order]
    router.weight.copy_(router.weight.bfloat16())
    for name in PROJECTIONS:
        lora = getattr(mlp, name)
        weight = lora.base.weight + lora.up.weight @ lora.down.weight
        lora.base.weight.copy_(weight[:, order] if name == "down_proj" else weight[order])
        setattr(mlp, name, lora.base)
    del router.mlp
