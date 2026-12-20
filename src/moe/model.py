import contextlib
import gc
from collections.abc import Callable, Iterator, Sequence

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    DynamicCache,
    PreTrainedModel,
)

from moe.samples import Sample
from shared import GPU, MoeConfig
from utils.log import terminal_progress

CHUNK = 2048


class _StopForwardError(Exception):
    pass


def _stop_forward(_: torch.nn.Module, __: tuple[torch.Tensor, ...]) -> None:
    raise _StopForwardError


def model_class(*, config: MoeConfig) -> type:
    return AutoModelForImageTextToText if config.is_muse else AutoModelForCausalLM


def load_model(*, config: MoeConfig) -> PreTrainedModel:
    gc.collect()  # accelerate's hooks keep a previous model alive in reference cycles
    if config.gpu is GPU.H100:
        # cuDNN compiles kernels outside the allocator as the KV cache changes shape.
        torch.backends.cuda.enable_cudnn_sdp(enabled=False)
    torch._C._accelerator_setAllocatorSettings("expandable_segments:True")  # noqa: SLF001
    return model_class(config=config).from_pretrained(
        config.model, dtype=torch.bfloat16, device_map="auto"
    )


def chunks(*, model: PreTrainedModel, tokens: list[int]) -> Iterator[torch.Tensor]:
    for offset in range(0, len(tokens), CHUNK):
        yield torch.tensor([tokens[offset : offset + CHUNK]], device=model.device)


def feed(
    *,
    model: PreTrainedModel,
    samples: list[Sample],
    description: str,
    modes: Sequence[Callable[[], None]] = (lambda: None,),
    stop_before: torch.nn.Module | None = None,
) -> None:
    progress = terminal_progress()
    bar = progress.add_task(description, total=sum(len(tokens) for _, tokens in samples))
    stop = (
        contextlib.nullcontext()
        if stop_before is None
        else stop_before.register_forward_pre_hook(_stop_forward, prepend=True)
    )
    with stop, torch.no_grad(), progress:
        for task, tokens in samples:
            caches = [DynamicCache(config=model.config) for _ in modes]
            for chunk in chunks(model=model, tokens=tokens):
                for mode, cache in zip(modes, caches, strict=True):
                    mode()
                    with contextlib.suppress(_StopForwardError):
                        model(input_ids=chunk, past_key_values=cache, logits_to_keep=1)
            progress.update(bar, description=f"{description} {task}", advance=len(tokens))
