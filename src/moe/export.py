import json
import shutil
from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from moe.quant import GROUP_SIZE
from moe.shared import Adapter, checkpoint_files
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


def export(*, adapters: list[Adapter], mtp: dict[str, torch.Tensor], config: MoeConfig) -> None:
    """Write the mixed-width decoder and corrected bf16 draft head as a vLLM checkpoint."""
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
    targets: dict[int, list[str]] = defaultdict(list)
    tensors = _tensors(adapters=adapters, mtp=mtp, targets=targets, config=config)
    _write_shards(tensors=tensors, out=out)
    model["quantization_config"] = {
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
    for name in FILES:
        if (source / name).is_file():
            shutil.copyfile(source / name, out / name)
    (out / "config.json").write_text(json.dumps(model, indent=2))


def _tensors(
    *,
    adapters: list[Adapter],
    mtp: dict[str, torch.Tensor],
    targets: dict[int, list[str]],
    config: MoeConfig,
) -> Iterator[tuple[str, torch.Tensor]]:
    gsq = config.data / "gsq"
    widths = json.loads((gsq / "bits.json").read_text())
    routers = {
        f"model.language_model.layers.{i}.mlp": adapter.router.weight.detach().cpu().bfloat16()
        for i, adapter in enumerate(adapters)
    }
    replaced = {f"{name}.weight" for name in widths}
    default = config.quant_bits[0]
    for path in sorted((gsq / str(default)).glob("*.safetensors")):
        # GSQ saves each MLP, attention and layer norm in its own file.
        tensors = _selected(path=path, widths=widths, default=default)
        replaced.update(tensors)
        prefix = _repack(tensors=tensors, widths=widths, targets=targets)
        if prefix:
            (bits,) = {widths[f"{prefix}.{proj}"] for proj in PROJECTIONS}
            local = {name.removeprefix(f"{prefix}."): value for name, value in tensors.items()}
            local["gate.weight"] = routers.pop(prefix)
            experts = _experts(prefix=prefix, weights=local, config=config, bits=bits)
            for name, tensor in experts:
                if name.endswith(".weight_packed"):
                    targets[bits].append(name.removesuffix(".weight_packed"))
                yield name, tensor
        else:
            yield from tensors.items()
    if routers:
        raise ValueError(f"Missing quantized MLPs: {', '.join(routers)}")
    yield from _experts(prefix=MTP, weights=mtp, config=config)
    for path in checkpoint_files(source=Path(config.model)):
        with safe_open(path, "pt") as file:
            for name in file.keys():  # noqa: SIM118
                if name not in replaced and not name.startswith(f"{MTP}."):
                    yield name, file.get_tensor(name)


def _selected(*, path: Path, widths: dict[str, int], default: int) -> dict[str, torch.Tensor]:
    """Read tensors from their chosen shards, keeping unquantized tensors from the first."""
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
    *, tensors: dict[str, torch.Tensor], widths: dict[str, int], targets: dict[int, list[str]]
) -> str | None:
    """Repack a GSQ file and return its MLP prefix if it needs splitting."""
    prefix = None
    for key, value in tensors.items():
        if key.endswith(".weight_packed"):
            name = key.removesuffix(".weight_packed")
            bits = widths[name]
            tensors[key] = _pack(packed=value, shape=tensors[f"{name}.weight_shape"], bits=bits)
            if ".mlp." in name:
                prefix = name.rsplit(".", 1)[0]
            else:
                targets[bits].append(name)
    return prefix


def _pack(*, packed: torch.Tensor, shape: torch.Tensor, bits: int) -> torch.Tensor:
    """Remove unused high bits in GSQ's int32 words. vLLM's Humming kernels read consecutive
    codes, including those spanning two words. Every group starts on a word boundary."""
    if 32 % bits == 0:
        return packed
    # Keep only complete codes in each word, then drop the last word's padding per row.
    words = packed.numpy()[..., None].view(np.uint8)
    stream = np.unpackbits(words, axis=-1, count=32 // bits * bits, bitorder="little")
    rows = stream.reshape(len(packed), -1)[:, : int(shape[1]) * bits]
    return torch.from_numpy(np.packbits(rows, axis=1, bitorder="little").view(np.int32))


def _experts(
    *, prefix: str, weights: dict[str, torch.Tensor], config: MoeConfig, bits: int | None = None
) -> Iterator[tuple[str, torch.Tensor]]:
    """Split the merged MLP in neuron order, with the shared neurons last."""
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
        # The zero shared gate gives sigmoid(0) = 0.5. Routed weights sum to one in vLLM.
        factor = 2 if shared else config.active_experts
        for proj in PROJECTIONS:
            name = f"{prefix}.{expert}.{proj}"
            down = proj == "down_proj"
            if bits is None:
                weight = weights[f"{proj}.weight"]
                part = weight[:, start:end] * factor if down else weight[start:end]
                yield f"{name}.weight", part.contiguous()
                continue
            packed = weights[f"{proj}.weight_packed"]
            scale = weights[f"{proj}.weight_scale"]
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
    pending = {}
    weight_map = {}
    total = size = 0
    shard = 1

    def flush() -> None:
        file = f"model-{shard:05d}.safetensors"
        save_file(pending, out / file, metadata={"format": "pt"})
        weight_map.update(dict.fromkeys(pending, file))
        pending.clear()

    for name, tensor in tensors:
        if pending and size + tensor.nbytes > SHARD_BYTES:
            flush()
            size = 0
            shard += 1
        pending[name] = tensor
        size += tensor.nbytes
        total += tensor.nbytes
    if pending:
        flush()
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2))
    logger.info("exported %.1f GB to %s", total / 1e9, out)
