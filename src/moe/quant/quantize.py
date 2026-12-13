import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import src.trainer as gsq_trainer
import torch
from main import train_all_layers  # GSQ's entry script, on the path from the Dockerfile
from safetensors import safe_open
from safetensors.torch import save_file
from src.config import (
    DataConfig,
    GPTQConfig,
    GSQConfig,
    ModelConfig,
    QuantizationConfig,
    TrainingConfig,
    WandBConfig,
)
from src.models.qwen35 import Qwen35Wrapper
from src.prior import gptq
from src.quantization import GumbelQuantizerInt
from torch.utils.data import DataLoader

from moe.quant.layer import Routing, merge
from moe.quant.rco import SEARCH_LENGTH, search
from moe.shared import Adapter, calibration_samples
from shared import MoeConfig
from utils.log import logger

# Groups that divide expert_width, so that no group spans two experts.
GROUP_SIZE = 64


def quantize(
    *, assignments: list[torch.Tensor], adapters: list[Adapter], config: MoeConfig
) -> None:
    """Quantize the MoE's experts, attention and linear attention with GSQ at every width of
    quant_bits, layer by layer on the MoE's routed outputs, into data/gsq/<width>. With several
    widths, RCO picks one per group of tensors. data/gsq then holds every tensor at its width, in
    the order of merge, and bits.json the widths, which with experts.pt and adapters.pt hold the
    quantized MoE."""
    if config.expert_width % GROUP_SIZE:
        sys.exit(f"expert_width must be a multiple of the quantization's {GROUP_SIZE}")
    directory = config.data / "gsq"
    held_out = calibration_samples(config=config, held_out=True)
    length = DataConfig().max_length
    train, validation = (
        DataLoader(_sequences(samples=samples, length=length), batch_size=config.quant_batch_size)
        for samples in (calibration_samples(config=config), held_out)
    )
    for width in config.quant_bits:
        logger.info(f"quantizing at {width} bits")
        gc.collect()  # accelerate's hooks keep an earlier model alive in reference cycles
        model = _MoeWrapper(
            assignments=assignments, adapters=adapters, config=config, width=width, length=length
        )
        gsq = GSQConfig(
            model=ModelConfig(name=config.model),
            data=DataConfig(batch_size=config.quant_batch_size),
            # GSQ only takes 2, 3 or 4 bits, so wider runs pass as 4 and _MoeWrapper widens them.
            # self_attn also quantizes the attention and the linear attention.
            quantization=QuantizationConfig(
                gsq_bits=min(width, 4), groupsize=GROUP_SIZE, self_attn=True
            ),
            training=TrainingConfig(
                num_epochs=config.quant_epochs,
                checkpoint_dir=str(directory / str(width)),
                eval_baseline=False,
                ppl_eval_every_n_layers=0,
                act_cache_dir="",  # keeps the activations in memory
            ),
            gptq=GPTQConfig(wbits=width, groupsize=GROUP_SIZE),
            wandb=WandBConfig(enabled=False),
        )
        # GPTQ, which GSQ starts from, takes its Hessians from the training sequences too.
        train_all_layers(model, train, validation, train, SimpleNamespace(logger=logger), gsq)
        del model
    chosen = {}
    if len(config.quant_bits) > 1:
        logger.info("searching the widths")
        gc.collect()
        chosen = search(
            assignments=assignments,
            adapters=adapters,
            config=config,
            directory=directory,
            sequences=torch.stack(_sequences(samples=held_out, length=SEARCH_LENGTH)),
        )
    _assemble(directory=directory, widths=config.quant_bits, chosen=chosen)


class _MoeWrapper(Qwen35Wrapper):
    """GSQ's wrapper for dense Qwen3.5 models, whose MLPs load as the MoE's merged experts and
    route like it. GSQ picks its wrapper by the repo name, which misses Qwen3.8."""

    def __init__(
        self,
        *,
        assignments: list[torch.Tensor],
        adapters: list[Adapter],
        config: MoeConfig,
        width: int,
        length: int,
    ) -> None:
        super().__init__(config.model, None, config.quant_batch_size, length, "cuda", "bfloat16")
        self._assignments = assignments
        self._adapters = adapters
        self._experts = config.experts
        for layer, adapter in zip(self.model.model.layers, adapters, strict=True):
            # transformers renamed the layers' layer_type, which GSQ reads, to block_type.
            layer.layer_type = layer.block_type
            Routing(mlp=layer.mlp, router=adapter.router.to(self.device), config=config)
        # GSQ saves the attention with compress_weight, which compressed-tensors 0.15 replaced by
        # the API that its _compress_weight adapts to for the MLP.
        self.compressor.compress_weight = lambda *, weight, scale, **_: self._compress_weight(
            weight, scale
        )
        # GSQ packs every width as 4 bits, and its integer quantizer works at any width, but GSQ
        # builds it at 3 bits for q_proj, k_proj and in_proj_qkv, so both take the run's width.
        self.quantization_config.config_groups.group_0.weights.num_bits = width

        def quantizer(*args: Any, **kwargs: Any) -> GumbelQuantizerInt:  # noqa: ANN401
            return GumbelQuantizerInt(*args, **kwargs | {"bits": width})

        gsq_trainer.GumbelQuantizerInt = gptq.GumbelQuantizerInt = quantizer

    def move_layer_to_gpu(self, layer_name: str) -> None:  # noqa: PLR0917
        super().move_layer_to_gpu(layer_name)
        index = int(layer_name.rsplit(".", 1)[1])
        merge(
            mlp=self.get_layer_module(index).mlp,
            assignment=self._assignments[index],
            adapter=self._adapters[index],
            experts=self._experts,
        )


def _sequences(*, samples: list[tuple[str, list[int]]], length: int) -> list[torch.Tensor]:
    """Cut the samples' tokens, one after another, into sequences of one length."""
    tokens = torch.tensor([token for _, sample in samples for token in sample])
    return list(tokens[: len(tokens) // length * length].view(-1, length))


def _assemble(*, directory: Path, widths: list[int], chosen: dict[str, int]) -> None:
    """Write GSQ's files with every quantized tensor at its chosen width, the first by default,
    and the rest, which no width changes, from the first."""
    bits = {}
    for path in sorted((directory / str(widths[0])).glob("*.safetensors")):
        tensors = {}
        for width in widths:
            with safe_open(directory / str(width) / path.name, "pt") as file:
                for key in file.keys():  # noqa: SIM118
                    base = key.rsplit(".", 1)[0]
                    if chosen.get(base.replace(".language_model", ""), widths[0]) == width:
                        tensors[key] = file.get_tensor(key)
                        if key.endswith(".weight_packed"):
                            bits[base] = width
        save_file(tensors, directory / path.name)
    (directory / "bits.json").write_text(json.dumps(bits, indent=2))
