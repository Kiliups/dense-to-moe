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
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, PreTrainedModel

from moe.d_router import routed_layers
from moe.e_distill import LoraMoe
from shared import MoeConfig
from utils.log import logger

PREFIX = "model.language_model"
GROUP_SIZE = 64
WINDOW = 8192
SCHEME = QuantizationScheme(
    targets=["Linear"],
    weights=QuantizationArgs(num_bits=4, strategy="group", group_size=GROUP_SIZE, symmetric=True),
)
INT4 = QuantizationConfig(
    config_groups={"group_0": SCHEME},
    ignore=["lm_head", "re:.*in_proj_[ab]$", "re:.*visual.*"],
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
        )
        dispatch_model(model)


@torch.no_grad()
def export(*, model: PreTrainedModel, mlps: nn.ModuleList, config: MoeConfig) -> None:
    source, out = Path(config.model), config.data / "model"
    shutil.copytree(source, out, ignore=shutil.ignore_patterns("*.safetensors*"))
    tensors = {}
    for path in source.glob("*.safetensors"):
        tensors |= {k: v for k, v in load_file(path).items() if not k.startswith("mtp.")}
    for index, mlp in enumerate(mlps):
        router = mlp.router.weight.bfloat16().cpu()
        tensors[f"{PREFIX}.layers.{index}.mlp.gate.weight"] = router
        tensors[f"{PREFIX}.layers.{index}.mlp.shared_expert_gate.weight"] = torch.zeros_like(
            router[:1]
        )
    for name, module in model.get_decoder().named_modules():
        if not hasattr(module, "weight_scale"):
            continue
        del tensors[f"{PREFIX}.{name}.weight"]
        parts = {name: (module.weight, module.weight_scale)}
        if ".mlp." in name:
            parts = _split_experts(name=name, module=module, config=config)
        for part, (weight, scale) in parts.items():
            packed = PackedQuantizationCompressor.compress(
                {"weight": weight, "weight_scale": scale}, SCHEME
            )
            tensors |= {f"{PREFIX}.{part}.{key}": value.cpu() for key, value in packed.items()}
    save_torch_state_dict(tensors, out)
    _write_config(path=out / "config.json", config=config)
    logger.info("exported the INT4 MoE to %s", out)


def _split_experts(
    *, name: str, module: nn.Module, config: MoeConfig
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    parent, projection = name.rsplit(".", 1)
    down = projection == "down_proj"
    shared = module.weight.shape[int(down)] - config.experts * config.expert_width
    widths = torch.tensor([config.expert_width] * config.experts + [shared])
    # vLLM's router weights sum to one, and its zero gate halves the shared expert.
    factors = [config.active_experts] * config.experts + [2] if down else [1] * len(widths)
    weights = module.weight.split(widths.tolist(), int(down))
    scales = module.weight_scale.split(
        (widths // GROUP_SIZE if down else widths).tolist(), int(down)
    )
    experts = [f"experts.{index}" for index in range(config.experts)] + ["shared_expert"]
    return {
        f"{parent}.{expert}.{projection}": (weight * factor, scale * factor)
        for expert, weight, scale, factor in zip(experts, weights, scales, factors, strict=True)
    }


def _write_config(*, path: Path, config: MoeConfig) -> None:
    model = json.loads(path.read_text())
    model["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
    model["model_type"] = "qwen3_5_moe"
    model["vision_config"]["model_type"] = "qwen3_5_moe_vision"
    text = model["text_config"]
    neurons = text.pop("intermediate_size")
    text |= {
        "model_type": "qwen3_5_moe_text",
        "num_experts": config.experts,
        "num_experts_per_tok": config.active_experts,
        "moe_intermediate_size": config.expert_width,
        "shared_expert_intermediate_size": neurons - config.experts * config.expert_width,
        "mtp_num_hidden_layers": 0,
    }
    model["quantization_config"] = INT4.model_dump(mode="json", exclude_none=True)
    path.write_text(json.dumps(model, indent=2))


@torch.no_grad()
def _merge_lora(*, mlp: LoraMoe) -> None:
    """Sort the merged neurons by expert, with the shared ones last."""
    router = mlp.router
    order = (router.experts % (len(router.weight) + 1)).argsort()
    router.experts = router.experts[order]
    router.weight.copy_(router.weight.bfloat16())
    for name in ("gate_proj", "up_proj", "down_proj"):
        lora = getattr(mlp, name)
        weight = lora.base.weight + lora.up.weight @ lora.down.weight
        lora.base.weight.copy_(weight[:, order] if name == "down_proj" else weight[order])
        setattr(mlp, name, lora.base)
    del router.mlp
