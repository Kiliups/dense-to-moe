import gc
import sys
from collections.abc import Callable, Sequence

import torch
from rich.console import Console
from rich.progress import Progress
from transformers import AutoModelForCausalLM, DynamicCache, PreTrainedModel

from shared import MoeConfig

# Tokens per forward pass through the cache, so a long call's activations fit in memory, and
# the replay's random ±1 sums of each neuron's contributions.
CHUNK = 2048


def load_model(*, config: MoeConfig) -> PreTrainedModel:
    gc.collect()  # accelerate's hooks keep a previous model alive in reference cycles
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
) -> None:
    """Run the samples through the model, once per mode, each with its own cache."""
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    bar = progress.add_task(description, total=sum(len(tokens) for _, tokens in samples))
    with torch.no_grad(), progress:
        for task, tokens in samples:
            caches = [DynamicCache(config=model.config) for _ in modes]
            for offset in range(0, len(tokens), CHUNK):
                for mode, cache in zip(modes, caches, strict=True):
                    mode()
                    model(
                        input_ids=torch.tensor(
                            [tokens[offset : offset + CHUNK]], device=model.device
                        ),
                        past_key_values=cache,
                        logits_to_keep=1,
                    )
            progress.update(bar, description=f"{description} {task}", advance=len(tokens))
