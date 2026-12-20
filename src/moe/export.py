import json
import shutil
from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np
import torch
from compressed_tensors.compressors.pack_quantized.helpers import pack_to_int32
from safetensors import safe_open
from safetensors.torch import save_file

from moe.layer import Adapter, Moe
from moe.merge import merge
from moe.quant import GROUP_SIZE
from moe.storage import checkpoint_files
from shared import MoeConfig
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

type Targets = dict[int, list[str]]


def export(*, adapters: list[Adapter], mtp: dict[str, torch.Tensor], config: MoeConfig) -> None:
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
    targets: Targets = defaultdict(list)
    tensors = _tensors(adapters=adapters, mtp=mtp, targets=targets, config=config)
    _write_shards(tensors=tensors, out=out)
    model["quantization_config"] = _quantization_config(targets=targets)
    _write_metadata(source=source, out=out, model=model)


def export_muse(*, moe: Moe, adapters: list[Adapter]) -> None:
    config = moe.config
    source = Path(config.model)
    out = config.data / "model"
    out.mkdir(exist_ok=True)
    model = json.loads((source / "config.json").read_text())
    architecture = "MuseGlimmerMoeForConditionalGeneration"
    model["architectures"] = [architecture]
    model["model_type"] = "muse_glimmer_moe"
    model["auto_map"] = {"AutoConfig": "muse.MuseGlimmerMoeConfig"}
    text = model["text_config"]
    text.update(
        hidden_act=text["hidden_activation"],
        num_experts=config.experts,
        num_experts_per_tok=config.active_experts,
        layer_top_k=[adapter.active or config.active_experts for adapter in adapters],
        moe_intermediate_size=config.expert_width,
        shared_expert_intermediate_size=text["intermediate_size"]
        - config.experts * config.expert_width,
        norm_topk_prob=True,
    )
    targets: Targets = defaultdict(list)
    _write_shards(tensors=_muse_tensors(moe=moe, adapters=adapters, targets=targets), out=out)
    if targets:
        model["quantization_config"] = _quantization_config(targets=targets)
    else:
        model["auto_map"]["AutoModelForImageTextToText"] = f"muse.{architecture}"
    shutil.copy(Path(__file__).with_name("muse.py"), out)
    _write_metadata(source=source, out=out, model=model)


def _muse_tensors(
    *, moe: Moe, adapters: list[Adapter], targets: Targets
) -> Iterator[tuple[str, torch.Tensor]]:
    config = moe.config
    routed = config.experts * config.expert_width
    layers = zip(moe.layers, adapters, strict=True)
    for index, (layer, adapter) in enumerate(layers):
        mlp = layer.decoder.mlp
        merge(mlp=mlp, assignment=layer.assignment, adapter=adapter, experts=config.experts)
        prefix = f"model.language_model.layers.{index}.mlp"
        router = adapter.router.weight.detach().cpu().bfloat16()
        active = adapter.active or config.active_experts
        if bits := config.expert_bits:
            weights = {"gate.weight": router}
            for name in PROJECTIONS:
                packed, scale = _quantize(weight=getattr(mlp, name).weight, bits=bits)
                weights[f"{name}.weight_packed"] = packed
                weights[f"{name}.weight_scale"] = scale
            experts = _experts(
                prefix=prefix, weights=weights, config=config, bits=bits, active=active
            )
            for name, tensor in experts:
                if name.endswith(".weight_packed"):
                    targets[bits].append(name.removesuffix(".weight_packed"))
                yield name, tensor
            continue
        yield f"{prefix}.gate.weight", router
        yield f"{prefix}.shared_expert_gate.weight", router.new_zeros(1, router.shape[1])
        gate, up, down = (getattr(mlp, name).weight.detach().cpu() for name in PROJECTIONS)
        shape = (config.experts, config.expert_width)
        yield (
            f"{prefix}.experts.gate_up_proj",
            torch.cat([weight[:routed].unflatten(0, shape) for weight in (gate, up)], dim=1),
        )
        yield (
            f"{prefix}.experts.down_proj",
            down[:, :routed].unflatten(1, shape).transpose(0, 1).contiguous() * active,
        )
        if routed < len(gate):
            yield f"{prefix}.shared_expert.gate_proj.weight", gate[routed:]
            yield f"{prefix}.shared_expert.up_proj.weight", up[routed:]
            yield f"{prefix}.shared_expert.down_proj.weight", down[:, routed:].contiguous() * 2
    for name, weight in moe.model.state_dict().items():
        if not (name.startswith("model.language_model.layers.") and ".mlp." in name):
            yield name, weight.cpu()


def _write_metadata(*, source: Path, out: Path, model: dict[str, Any]) -> None:
    for name in FILES:
        if (source / name).is_file():
            shutil.copyfile(source / name, out / name)
    (out / "config.json").write_text(json.dumps(model, indent=2))


def _quantization_config(*, targets: Targets) -> dict[str, Any]:
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "quantization_status": "compressed",
        "ignore": ["lm_head"],
        "config_groups": {
            f"group_{bits}": {
                "targets": names,
                "weights": {
                    "num_bits": bits,
                    "type": "int",
                    "strategy": "group",
                    "group_size": GROUP_SIZE,
                    "symmetric": True,
                },
            }
            for bits, names in sorted(targets.items())
        },
    }


def _tensors(
    *,
    adapters: list[Adapter],
    mtp: dict[str, torch.Tensor],
    targets: Targets,
    config: MoeConfig,
) -> Iterator[tuple[str, torch.Tensor]]:
    gsq = config.data / "gsq"
    widths = json.loads((gsq / "bits.json").read_text())
    routers = {
        f"model.language_model.layers.{index}.mlp": adapter.router.weight.detach().cpu().bfloat16()
        for index, adapter in enumerate(adapters)
    }
    replaced = {f"{name}.weight" for name in widths}
    default = config.quant_bits[0]
    for path in sorted((gsq / str(default)).glob("*.safetensors")):
        tensors = _chosen_widths(path=path, widths=widths, default=default)
        replaced.update(tensors)
        mlp = _repack(tensors=tensors, widths=widths, targets=targets)
        if mlp is None:
            yield from tensors.items()
            continue
        (bits,) = {widths[f"{mlp}.{projection}"] for projection in PROJECTIONS}
        weights = {name.removeprefix(f"{mlp}."): value for name, value in tensors.items()}
        weights["gate.weight"] = routers.pop(mlp)
        for name, tensor in _experts(prefix=mlp, weights=weights, config=config, bits=bits):
            if name.endswith(".weight_packed"):
                targets[bits].append(name.removesuffix(".weight_packed"))
            yield name, tensor
    if routers:
        raise ValueError(f"Missing quantized MLPs: {', '.join(routers)}")
    yield from _experts(prefix=MTP, weights=mtp, config=config)
    for path in checkpoint_files(source=Path(config.model)):
        with safe_open(path, "pt") as file:
            for name in file.keys():  # noqa: SIM118
                if name not in replaced and not name.startswith(f"{MTP}."):
                    yield name, file.get_tensor(name)


def _chosen_widths(*, path: Path, widths: dict[str, int], default: int) -> dict[str, torch.Tensor]:
    tensors = {}
    with ExitStack() as stack:
        files = {default: stack.enter_context(safe_open(path, "pt"))}
        for key in files[default].keys():  # noqa: SIM118
            width = widths.get(key.rsplit(".", 1)[0], default)
            if width not in files:
                shard = path.parent.parent / str(width) / path.name
                files[width] = stack.enter_context(safe_open(shard, "pt"))
            tensors[key] = files[width].get_tensor(key)
    return tensors


def _repack(
    *, tensors: dict[str, torch.Tensor], widths: dict[str, int], targets: Targets
) -> str | None:
    mlp = None
    for key, value in tensors.items():
        if key.endswith(".weight_packed"):
            name = key.removesuffix(".weight_packed")
            bits = widths[name]
            tensors[key] = _pack(packed=value, shape=tensors[f"{name}.weight_shape"], bits=bits)
            if ".mlp." in name:
                mlp = name.rsplit(".", 1)[0]
            else:
                targets[bits].append(name)
    return mlp


def _pack(*, packed: torch.Tensor, shape: torch.Tensor, bits: int) -> torch.Tensor:
    # vLLM's Humming kernels read codes across int32 words, GSQ pads every word's high bits.
    if 32 % bits == 0:
        return packed
    words = packed.numpy()[..., None].view(np.uint8)
    stream = np.unpackbits(words, axis=-1, count=32 // bits * bits, bitorder="little")
    rows = stream.reshape(len(packed), -1)[:, : int(shape[1]) * bits]
    return torch.from_numpy(np.packbits(rows, axis=1, bitorder="little").view(np.int32))


def _quantize(*, weight: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    groups = weight.detach().unflatten(-1, (-1, GROUP_SIZE))
    limit = (1 << (bits - 1)) - 1
    scale = (groups.abs().amax(dim=-1) / limit).clamp_min_(torch.finfo(weight.dtype).tiny)
    codes = (groups.float() / scale.unsqueeze(-1)).round_().clamp_(-limit, limit).to(torch.int8)
    return pack_to_int32(codes.flatten(-2), bits).cpu(), scale.cpu()


def _experts(
    *,
    prefix: str,
    weights: dict[str, torch.Tensor],
    config: MoeConfig,
    bits: int | None = None,
    active: int | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    router = weights["gate.weight"]
    hidden = router.shape[1]
    yield f"{prefix}.gate.weight", router
    yield f"{prefix}.shared_expert_gate.weight", router.new_zeros(1, hidden)
    neurons = len(weights["gate_proj.weight_packed" if bits else "gate_proj.weight"])
    for index in range(config.experts + 1):
        shared = index == config.experts
        start = index * config.expert_width
        end = neurons if shared else start + config.expert_width
        if start == end:
            continue
        expert = "shared_expert" if shared else f"experts.{index}"
        # vLLM gates the shared expert by sigmoid(0) = 0.5 and normalizes the routed weights to 1.
        factor = 2 if shared else active or config.active_experts
        for projection in PROJECTIONS:
            name = f"{prefix}.{expert}.{projection}"
            down = projection == "down_proj"
            if bits is None:
                weight = weights[f"{projection}.weight"]
                part = weight[:, start:end] * factor if down else weight[start:end]
                yield f"{name}.weight", part.contiguous()
                continue
            packed = weights[f"{projection}.weight_packed"]
            scale = weights[f"{projection}.weight_scale"]
            if down:
                packed = packed[:, start * bits // 32 : end * bits // 32]
                scale = scale[:, start // GROUP_SIZE : end // GROUP_SIZE] * factor
            else:
                packed, scale = packed[start:end], scale[start:end]
            shape = (hidden, end - start) if down else (end - start, hidden)
            yield f"{name}.weight_packed", packed.contiguous()
            yield f"{name}.weight_scale", scale.contiguous()
            yield f"{name}.weight_shape", torch.tensor(shape)


def _write_shards(*, tensors: Iterator[tuple[str, torch.Tensor]], out: Path) -> None:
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
