import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import torch
from compressed_tensors import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from compressed_tensors.quantization.utils import calculate_qparams
from safetensors import safe_open
from safetensors.torch import save_file

from moe.gptq import collect_hessians, embed_windows, gptq, replay
from moe.layer import Adapter, Moe
from moe.merge import Routing, merge
from moe.samples import Sample
from moe.storage import checkpoint_files
from shared import MoeConfig
from shared.config import INT4_GROUP_SIZE
from utils.log import logger

SHARD_BYTES = 5 * 2**30
FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "merges.txt",
    "vocab.json",
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
)
MTP = "mtp.layers.0.mlp"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")

INT4 = QuantizationArgs(num_bits=4, strategy="group", group_size=INT4_GROUP_SIZE, symmetric=True)
SCHEME = QuantizationScheme(targets=["Linear"], weights=INT4)


@torch.no_grad()
def export(
    *, moe: Moe, adapters: list[Adapter], mtp: dict[str, torch.Tensor], samples: list[Sample]
) -> None:
    """Quantize and pack layer by layer, keeping the dequantized MoE in place for evaluation."""
    config = moe.config
    source = Path(config.model)
    out = config.data / "model"
    out.mkdir(exist_ok=True)
    model = json.loads((source / "config.json").read_text())
    text = model["text_config"]
    shared = text.pop("intermediate_size") - config.experts * config.expert_width
    if len(adapters) != text["num_hidden_layers"]:
        raise ValueError("Expected a trained router for each decoder layer")
    model["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
    model["model_type"] = "qwen3_5_moe"
    if "vision_config" in model:
        model["vision_config"]["model_type"] = "qwen3_5_moe_vision"
    text.update(
        model_type="qwen3_5_moe_text",
        num_experts=config.experts,
        num_experts_per_tok=config.active_experts,
        moe_intermediate_size=config.expert_width,
        shared_expert_intermediate_size=shared,
        norm_topk_prob=True,
    )
    tensors = _tensors(moe=moe, adapters=adapters, mtp=mtp, samples=samples)
    targets = _write_shards(tensors=tensors, out=out)
    model["quantization_config"] = _quantization_config(targets=targets)
    for name in FILES:
        if (source / name).is_file():
            shutil.copyfile(source / name, out / name)
    (out / "config.json").write_text(json.dumps(model, indent=2))


def _quantization_config(*, targets: list[str]) -> dict[str, Any]:
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "ignore": ["lm_head"],
        "config_groups": {
            "group_0": {
                "targets": targets,
                "weights": INT4.model_dump(mode="json", exclude_none=True),
            }
        },
    }


def _pack(*, weight: torch.Tensor, hessian: torch.Tensor) -> dict[str, torch.Tensor]:
    groups = weight.unflatten(1, (-1, INT4_GROUP_SIZE))
    low, high = torch.aminmax(groups, dim=-1)
    scale, _ = calculate_qparams(low, high, INT4)
    gptq(weight=weight, scale=scale, hessian=hessian)
    packed = PackedQuantizationCompressor.compress(
        {"weight": weight, "weight_scale": scale}, SCHEME
    )
    return {name: tensor.cpu() for name, tensor in packed.items()}


def _tensors(
    *, moe: Moe, adapters: list[Adapter], mtp: dict[str, torch.Tensor], samples: list[Sample]
) -> Iterator[tuple[str, torch.Tensor]]:
    config = moe.config
    rotary = moe.model.model.rotary_emb
    windows = embed_windows(model=moe.model, samples=samples)
    replaced = set()
    for index, (layer, adapter) in enumerate(zip(moe.layers, adapters, strict=True)):
        logger.info("quantizing layer %d/%d", index + 1, len(adapters))
        prefix = f"model.language_model.layers.{index}"
        decoder = layer.decoder
        mlp = decoder.mlp
        merge(mlp=mlp, assignment=layer.assignment, adapter=adapter, experts=config.experts)
        Routing(mlp=mlp, router=adapter.router, config=config)
        weights = {"gate.weight": adapter.router.weight.cpu().bfloat16()}
        # Keep the small recurrent gates at their original precision.
        linears = {
            name: module
            for name, module in decoder.named_modules()
            if isinstance(module, torch.nn.Linear) and not name.endswith(("in_proj_a", "in_proj_b"))
        }
        hessians = collect_hessians(
            decoder=decoder, linears=linears, windows=windows, rotary=rotary
        )
        for name, module in linears.items():
            replaced.add(f"{prefix}.{name}.weight")
            packed = _pack(weight=module.weight, hessian=hessians.pop(name))
            for key, value in packed.items():
                if name.startswith("mlp."):
                    weights[f"{name.removeprefix('mlp.')}.{key}"] = value
                else:
                    yield f"{prefix}.{name}.{key}", value
        windows = replay(decoder=decoder, windows=windows, rotary=rotary)
        yield from _experts(prefix=f"{prefix}.mlp", weights=weights, config=config)
    yield from _experts(prefix=MTP, weights=mtp, config=config)
    for path in checkpoint_files(source=Path(config.model)):
        with safe_open(path, "pt") as file:
            for name in file.keys():  # noqa: SIM118
                if name not in replaced and not name.startswith(f"{MTP}."):
                    yield name, file.get_tensor(name)


def _experts(
    *, prefix: str, weights: dict[str, torch.Tensor], config: MoeConfig
) -> Iterator[tuple[str, torch.Tensor]]:
    router = weights["gate.weight"]
    hidden = router.shape[1]
    yield f"{prefix}.gate.weight", router
    yield f"{prefix}.shared_expert_gate.weight", router.new_zeros(1, hidden)
    neurons = len(weights["gate_proj.weight_packed" if prefix != MTP else "gate_proj.weight"])
    for index in range(config.experts + 1):
        shared = index == config.experts
        start = index * config.expert_width
        end = neurons if shared else start + config.expert_width
        if start == end:
            continue
        expert = "shared_expert" if shared else f"experts.{index}"
        # vLLM gates the shared expert by sigmoid(0) = 0.5 and normalizes the routed weights to 1.
        factor = 2 if shared else config.active_experts
        for projection in PROJECTIONS:
            name = f"{prefix}.{expert}.{projection}"
            down = projection == "down_proj"
            if prefix == MTP:
                weight = weights[f"{projection}.weight"]
                part = weight[:, start:end] * factor if down else weight[start:end]
                yield f"{name}.weight", part.contiguous()
                continue
            packed = weights[f"{projection}.weight_packed"]
            scale = weights[f"{projection}.weight_scale"]
            if down:
                packed = packed[:, start // 8 : end // 8]
                scale = scale[:, start // INT4_GROUP_SIZE : end // INT4_GROUP_SIZE] * factor
            else:
                packed, scale = packed[start:end], scale[start:end]
            shape = (hidden, end - start) if down else (end - start, hidden)
            yield f"{name}.weight_packed", packed.contiguous()
            yield f"{name}.weight_scale", scale.contiguous()
            yield f"{name}.weight_shape", torch.tensor(shape)


def _write_shards(*, tensors: Iterator[tuple[str, torch.Tensor]], out: Path) -> list[str]:
    weight_map, total = {}, 0
    for number, shard in enumerate(_shards(tensors=tensors), start=1):
        file = f"model-{number:05d}.safetensors"
        save_file(shard, out / file, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(shard, file))
        total += sum(tensor.nbytes for tensor in shard.values())
        shard.clear()  # Release these tensors before the iterator builds the next shard.
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    logger.info("exported %.1f GB to %s", total / 1e9, out)
    return [
        name.removesuffix(".weight_packed")
        for name in weight_map
        if name.endswith(".weight_packed")
    ]


def _shards(*, tensors: Iterator[tuple[str, torch.Tensor]]) -> Iterator[dict[str, torch.Tensor]]:
    shard, size = {}, 0
    for name, tensor in tensors:
        if shard and size + tensor.nbytes > SHARD_BYTES:
            yield shard
            shard, size = {}, 0
        shard[name] = tensor
        size += tensor.nbytes
    if shard:
        yield shard
