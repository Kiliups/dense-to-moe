import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import torch
from compressed_tensors.compressors import PackedQuantizationCompressor
from compressed_tensors.utils import get_direct_state_dict
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForImageTextToText, DynamicCache, PreTrainedModel

from shared.store import GPU, get_store

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
KV_DTYPES = {"fp8": E4M3, "fp8_e4m3": E4M3, "fp8_e5m2": E5M2}  # vLLM's FP8 --kv-cache-dtype
# The MTP drafter has its own layers, whose scales must not replace the model's.
KV_SCALE = re.compile(r"(?<!mtp\.)layers\.(\d+)\.self_attn\.([kv])_scale$")


def unpack_weight(*, module: torch.nn.Module) -> torch.Tensor:
    state = get_direct_state_dict(module)
    return PackedQuantizationCompressor.decompress(state, module.quantization_scheme)["weight"]


def load_model(*, model: str) -> PreTrainedModel:
    config = AutoConfig.from_pretrained(model)
    # compressed-tensors can't size FP8 KV for a multimodal config, so the replay does it itself.
    config.quantization_config["kv_cache_scheme"] = None
    # The quantization config names multimodal module paths, which AutoModelForCausalLM lacks.
    llm = cast(
        "Any",
        AutoModelForImageTextToText.from_pretrained(
            model, config=config, dtype=torch.half, attn_implementation="sdpa"
        ),
    ).to("cuda")
    if get_store().gpu is GPU.H100:
        return llm
    # The fully unpacked model outgrows the V100, so each layer is unpacked only while it runs.
    llm.ct_decompress_hook.remove()
    for module in llm.modules():
        if hasattr(module, "weight_packed"):
            module.register_forward_pre_hook(
                lambda m, _: setattr(m, "weight", unpack_weight(module=m))
            )
            module.register_forward_hook(lambda m, *_: delattr(m, "weight"))
    return llm


def kv_cache_factory(*, model: str, llm: PreTrainedModel, kv: str) -> Callable[[], Any]:
    """Return a factory of caches that hold K and V as they come back from vLLM's FP8 KV cache."""
    if (dtype := KV_DTYPES.get(kv)) is None:
        return lambda: None
    # vLLM reads static per-head KV scales from the checkpoint and keeps them in FP32.
    scales = {}
    root = Path(snapshot_download(model, allow_patterns="*.safetensors"))
    for path in root.glob("*.safetensors"):
        with safe_open(path, framework="pt", device="cuda") as file:
            for key in file.keys():  # noqa: SIM118
                if match := KV_SCALE.search(key):
                    # Broadcast over [batch, heads, tokens, head_dim].
                    scales[int(match[1]), match[2]] = file.get_tensor(key).float().view(-1, 1, 1)
    limit = torch.finfo(dtype).max

    def round_trip(*, x: torch.Tensor, scale: torch.Tensor | float) -> torch.Tensor:
        # Through FP8 and back; vLLM saturates instead of overflowing to NaN.
        return ((x.float() / scale).clamp(-limit, limit).to(dtype).float() * scale).to(x)

    def new_cache() -> DynamicCache:
        cache = DynamicCache(config=llm.config)
        update = cache.update

        def quantized_update(*args: Any) -> Any:  # noqa: ANN401
            key, value, layer, *rest = args  # Transformers passes these positionally.
            # vLLM uses 1.0 without checkpoint scales.
            key = round_trip(x=key, scale=scales.get((layer, "k"), 1.0))
            value = round_trip(x=value, scale=scales.get((layer, "v"), 1.0))
            return update(key, value, layer, *rest)

        cache.update = quantized_update  # pyright: ignore[reportAttributeAccessIssue]
        return cache

    return new_cache
