import gc
import json
import shutil
import sys
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import src.trainer as gsq_trainer
import torch
from main import train_all_layers  # GSQ's entry script, on the path from the Dockerfile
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

from moe.layer import Adapter
from moe.merge import Routing, merge
from moe.quant import GROUP_SIZE
from moe.quant.rco import SEARCH_LENGTH, Database, search
from moe.samples import Sample, Samples
from moe.storage import scratch_dir
from shared import MoeConfig
from utils.log import logger

GSQ_SCRATCH = 2 * 2**30


def quantize(
    *, assignments: list[torch.Tensor], adapters: list[Adapter], samples: Samples, config: MoeConfig
) -> None:
    if config.expert_width % GROUP_SIZE:
        sys.exit(f"expert_width must be a multiple of the quantization's {GROUP_SIZE}")
    directory = config.data / "gsq"
    length = DataConfig().max_length
    train, validation = (
        DataLoader(_sequences(samples=split, length=length), batch_size=config.quant_batch_size)
        for split in (samples.train, samples.validation)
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
            quantization=QuantizationConfig(
                gsq_bits=min(width, 4), groupsize=GROUP_SIZE, self_attn=True
            ),
            training=TrainingConfig(
                num_epochs=config.quant_epochs,
                checkpoint_dir=str(model.destination),
                eval_baseline=False,
                ppl_eval_every_n_layers=0,
                act_cache_dir="",
            ),
            gptq=GPTQConfig(wbits=width, groupsize=GROUP_SIZE),
            wandb=WandBConfig(enabled=False),
        )
        with (
            scratch_dir(config=config, fallback=model.destination, required=GSQ_SCRATCH) as scratch,
            ThreadPoolExecutor(max_workers=1) as writer,
        ):
            if scratch != model.destination:
                gsq.training.checkpoint_dir = str(scratch / "current")
                model.writer = writer
            train_all_layers(model, train, validation, train, SimpleNamespace(logger=logger), gsq)
            model.wait_for_write()
        del model
    database = Database(directory=directory, widths=config.quant_bits)
    chosen = {}
    if len(config.quant_bits) > 1:
        logger.info("searching the widths")
        gc.collect()
        chosen = search(
            assignments=assignments,
            adapters=adapters,
            config=config,
            database=database,
            sequences=torch.stack(_sequences(samples=samples.validation, length=SEARCH_LENGTH)),
        )
    bits = {
        base: chosen.get(name, config.quant_bits[0]) for name, (_, base) in database.files.items()
    }
    (directory / "bits.json").write_text(json.dumps(bits, indent=2))


class _MoeWrapper(Qwen35Wrapper):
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
        self.destination = config.data / "gsq" / str(width)
        self.writer: ThreadPoolExecutor | None = None
        self._pending: Future[None] | None = None
        for layer, adapter in zip(self.model.model.layers, adapters, strict=True):
            # transformers renamed the layers' layer_type, which GSQ reads, to block_type.
            layer.layer_type = layer.block_type
            Routing(mlp=layer.mlp, router=adapter.router.to(self.device), config=config)
        # GSQ saves the attention with compress_weight, which compressed-tensors 0.15 replaced.
        self.compressor.compress_weight = lambda *, weight, scale, **_: self._compress_weight(
            weight, scale
        )
        # GSQ packs every width as 4 bits but builds q_proj, k_proj and in_proj_qkv at 3 bits.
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

    def wait_for_write(self) -> None:
        if self._pending is not None:
            self._pending.result()

    def offload_to_meta(self, layer_name: str) -> None:  # noqa: PLR0917
        super().offload_to_meta(layer_name)
        if self.writer is not None:
            self.wait_for_write()
            current = Path(self.save_dir)
            ready = current.rename(current.with_name("ready"))
            self._pending = self.writer.submit(_publish, source=ready, destination=self.destination)


def _publish(*, source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for path in sorted(source.iterdir(), key=lambda path: path.name == "progress.json"):
        temporary = destination / f"{path.name}.tmp"
        try:
            shutil.copyfile(path, temporary)
            temporary.replace(destination / path.name)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise
        path.unlink()
    source.rmdir()


def _sequences(*, samples: list[Sample], length: int) -> list[torch.Tensor]:
    tokens = torch.tensor([token for _, sample in samples for token in sample])
    return list(tokens[: len(tokens) // length * length].view(-1, length))
