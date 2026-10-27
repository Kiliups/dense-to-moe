import json
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from inspect_ai.event import ModelEvent, SpanBeginEvent
from inspect_ai.log import list_eval_logs, read_eval_log
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

# Every STRIDE-th token of the whole call is recorded.
STRIDE = 16
CHUNK_SIZE = 256 * STRIDE


def _load_model(base_model: str, masks: dict[str, Any]) -> PreTrainedModel:
    # 4-bit weights fit the whole model on the V100S, which has no bfloat16 support
    # and no FlashAttention 2, so it computes in float16 with PyTorch's SDPA kernels.
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        ),
        dtype=torch.float16,
        device_map="cuda",
        attn_implementation="sdpa",
    )

    def record(name: str):
        def hook(module: torch.nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            # The input of a down-projection is the FFN's intermediate neuron activation.
            rows = args[0][0, ::STRIDE]
            if not rows.isfinite().all():
                raise FloatingPointError(f"{name} activations overflow float16")
            # A positive value marks an active neuron; packing stores eight per byte.
            mask = np.packbits((rows > 0).cpu().numpy(), axis=-1)
            masks[name] = np.concatenate([masks[name], mask]) if name in masks else mask
            masks["neuron_count"] = np.array(rows.shape[-1])

        return hook

    # Every chunk of a call appends to the masks of all layers through these hooks.
    for name, module in model.named_modules():
        if name.endswith("mlp.down_proj"):
            module.register_forward_pre_hook(record(name))
    return model


def _tokenize(
    tokenizer: PreTrainedTokenizerBase, event: object, model: str
) -> tuple[int, ...] | None:
    # Only successful calls to the evaluated model can be replayed.
    if (
        not isinstance(event, ModelEvent)
        or event.error is not None
        or event.call is None
        or event.call.response is None
        or not event.model.endswith(model)
    ):
        return None
    request: dict[str, Any] = event.call.request
    response: dict[str, Any] = event.call.response
    options = {**request, **(request.get("extra_body") or {})}
    # Append the recorded answer so it is replayed instead of generating a new one.
    messages = deepcopy([*request["messages"], response["choices"][0]["message"]])
    for message in messages:
        # The chat template expects plain text content, so only the text parts are kept.
        if isinstance(message.get("content"), list):
            message["content"] = "".join(
                part["text"] for part in message["content"] if part["type"] == "text"
            )
        # The API sends tool arguments as JSON strings, the chat template expects dicts.
        for call in message.get("tool_calls") or []:
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    tokens = tokenizer.apply_chat_template(
        messages,
        tools=options.get("tools"),
        tokenize=True,
        return_dict=False,
        **options.get("chat_template_kwargs", {}),
    )
    return tuple(cast(list[int], tokens))


def _replay(llm: PreTrainedModel, tokens: tuple[int, ...]) -> None:
    cache = None
    with torch.inference_mode():
        for start in range(0, len(tokens), CHUNK_SIZE):
            chunk = torch.tensor([tokens[start : start + CHUNK_SIZE]], device=llm.device)
            output = llm(chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = output.past_key_values


def log_activations(base_model: str, model: str, run_dir: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    masks: dict[str, Any] = {}
    llm = _load_model(base_model, masks)
    captured = 0
    # One write overlaps the next replay, so the queue never holds more than one capture.
    writer = ThreadPoolExecutor(max_workers=1)
    pending: Future[None] | None = None
    for info in list_eval_logs(str(run_dir)):
        log = read_eval_log(info, resolve_attachments=True)
        for sample in log.samples or []:
            # Keyed by tokens, so identical calls are only captured once.
            calls: dict[tuple[int, ...], str] = {}
            for event in sample.events:
                # Scoring comes last; its judge calls would skew the masks toward grading.
                if isinstance(event, SpanBeginEvent) and event.type == "scorer":
                    break
                tokens = _tokenize(tokenizer, event, model)
                if tokens is not None:
                    calls[tokens] = event.uuid or ""
            for tokens, event_id in calls.items():
                # Agent turns repeat the whole conversation so far, so a call whose tokens
                # start a longer call would only capture the same activations again.
                if any(
                    len(other) > len(tokens) and other[: len(tokens)] == tokens for other in calls
                ):
                    continue
                masks.clear()
                _replay(llm, tokens)
                source = {"log": info.name, "sample_id": sample.id, "event_id": event_id}
                if pending is not None:
                    pending.result()
                pending = writer.submit(
                    np.savez_compressed,
                    out_dir / f"{captured:06}.npz",
                    **masks,
                    token_ids=np.array(tokens[::STRIDE], dtype=np.int32),
                    token_stride=STRIDE,
                    model=base_model,
                    source=json.dumps(source),
                )
                captured += 1
    writer.shutdown()
    if pending is not None:
        pending.result()
    return captured
