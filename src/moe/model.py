import gc
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, DynamicCache, PreTrainedModel
from transformers.masking_utils import create_causal_mask

from moe.samples import Sample
from shared import GPU, MoeConfig
from utils.log import terminal_progress

CHUNK = 2048


def configure_gpu(*, config: MoeConfig) -> None:
    if config.gpu is GPU.H100:
        # cuDNN compiles kernels outside the allocator as the KV cache changes shape.
        torch.backends.cuda.enable_cudnn_sdp(enabled=False)
    torch._C._accelerator_setAllocatorSettings("expandable_segments:True")  # noqa: SLF001


def load_model(*, config: MoeConfig) -> PreTrainedModel:
    gc.collect()  # accelerate's hooks keep a previous model alive in reference cycles
    configure_gpu(config=config)
    return AutoModelForCausalLM.from_pretrained(
        config.model, dtype=torch.bfloat16, device_map="auto"
    )


def chunks(*, model: PreTrainedModel, tokens: list[int]) -> Iterator[torch.Tensor]:
    for offset in range(0, len(tokens), CHUNK):
        yield torch.tensor([tokens[offset : offset + CHUNK]], device=model.device)


def run_decoder(
    *, decoder: torch.nn.Module, hidden: torch.Tensor, rotary: torch.nn.Module
) -> torch.Tensor:
    positions = torch.arange(hidden.shape[1], device=hidden.device)[None]
    mask = None
    if decoder.block_type == "full_attention":
        mask = create_causal_mask(
            config=rotary.config,
            inputs_embeds=hidden,
            attention_mask=None,
            past_key_values=None,
            position_ids=positions,
        )
    return decoder(hidden, position_embeddings=rotary(hidden, positions), attention_mask=mask)


@dataclass
class Replay:
    prepare: Callable[[], None] = lambda: None
    inputs: torch.Tensor | None = None
    outputs: torch.Tensor | None = None


@torch.no_grad()
def feed(
    *,
    model: PreTrainedModel,
    samples: list[Sample],
    description: str,
    streams: list[Replay] | None = None,
) -> None:
    streams = streams or [Replay()]
    progress = terminal_progress()
    bar = progress.add_task(description, total=sum(len(tokens) for _, tokens, _ in samples))
    offset = 0
    with progress:
        for task, tokens, _ in samples:
            caches = [DynamicCache(config=model.config) for _ in streams]
            for chunk in chunks(model=model, tokens=tokens):
                rows = slice(offset, offset + chunk.shape[1])
                for stream, cache in zip(streams, caches, strict=True):
                    stream.prepare()
                    if stream.inputs is None:
                        inputs = {"input_ids": chunk}
                    else:
                        inputs = {"inputs_embeds": stream.inputs[rows].to(model.device)[None]}
                    hidden = model.model(**inputs, past_key_values=cache).last_hidden_state
                    if stream.outputs is not None:
                        stream.outputs[rows].copy_(hidden[0])
                offset = rows.stop
            progress.update(bar, description=f"{description} {task}", advance=len(tokens))
