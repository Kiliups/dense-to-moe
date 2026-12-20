import contextlib
import gc
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from rich.console import Console
from rich.progress import Progress
from transformers import AutoModelForCausalLM, DynamicCache, PreTrainedModel

from shared import GPU, MoeConfig

# Tokens per forward pass through the cache, so a long call's activations fit in memory, and
# the replay's random ±1 sums of each neuron's contributions.
CHUNK = 2048


class _StopForwardError(Exception):
    """Internal signal raised by a pre-hook to skip layers after the active block."""


def _stop_forward(_: torch.nn.Module, __: tuple[torch.Tensor, ...]) -> None:
    raise _StopForwardError


def checkpoint_files(*, source: Path, prefix: str = "") -> list[Path]:
    index = source / "model.safetensors.index.json"
    if not index.exists():
        return [source / "model.safetensors"]
    weights = json.loads(index.read_text())["weight_map"]
    return sorted({source / file for name, file in weights.items() if name.startswith(prefix)})


def load_model(*, config: MoeConfig) -> PreTrainedModel:
    gc.collect()  # accelerate's hooks keep a previous model alive in reference cycles
    if config.gpu is GPU.H100:
        # cuDNN compiles kernels outside the allocator as the KV cache changes shape.
        torch.backends.cuda.enable_cudnn_sdp(enabled=False)
    torch._C._accelerator_setAllocatorSettings("expandable_segments:True")  # noqa: SLF001
    return AutoModelForCausalLM.from_pretrained(
        config.model, dtype=torch.bfloat16, device_map="auto"
    )


def feed(
    *,
    model: PreTrainedModel,
    samples: list[tuple[str, list[int]]],
    description: str,
    modes: Sequence[Callable[[], None]] = (lambda: None,),
    stop_before: torch.nn.Module | None = None,
) -> None:
    """Run the samples through the model, once per mode, each with its own cache."""
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    bar = progress.add_task(description, total=sum(len(tokens) for _, tokens in samples))
    hook = (
        stop_before.register_forward_pre_hook(_stop_forward, prepend=True)
        if stop_before is not None
        else contextlib.nullcontext()
    )
    with hook, torch.no_grad(), progress:
        for task, tokens in samples:
            caches = [DynamicCache(config=model.config) for _ in modes]
            for offset in range(0, len(tokens), CHUNK):
                chunk = torch.tensor([tokens[offset : offset + CHUNK]], device=model.device)
                for mode, cache in zip(modes, caches, strict=True):
                    mode()
                    with contextlib.suppress(_StopForwardError):
                        model(input_ids=chunk, past_key_values=cache, logits_to_keep=1)
            progress.update(bar, description=f"{description} {task}", advance=len(tokens))
