import copy
import json
from collections.abc import Iterator
from functools import partial
from pathlib import Path
from typing import Any, cast

from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLogInfo, EvalSample, list_eval_logs, read_eval_log_samples
from transformers import PreTrainedTokenizerBase

from shared.utils import logger


def _final_event(*, sample: EvalSample) -> ModelEvent | None:
    # The last agent call that ended normally holds the longest context the server saw.
    for event in reversed(sample.events):
        if isinstance(event, ModelEvent) and event.origin in {None, "agent"} and not event.error:
            output = event.output
            if output.choices and output.usage and output.stop_reason != "model_length":
                return event
    return None


def tokenize(*, tokenizer: PreTrainedTokenizerBase, event: ModelEvent) -> tuple[list[int], int]:
    if event.call is None or event.call.response is None:
        raise ValueError("the log has no raw model call; run calibration with log_model_api=True")
    # Exactly what the server received and returned, so the replay matches its tokens.
    request, response = cast("dict[str, Any]", event.call.request), event.call.response
    # Copied, since the log may share one dict between identical messages.
    messages = copy.deepcopy([*request["messages"], cast("Any", response)["choices"][0]["message"]])
    for message in messages:
        # vLLM parses tool arguments before templating; the template reads reasoning_content.
        for call in message.get("tool_calls") or []:
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        if "reasoning" in message:
            message["reasoning_content"] = message.pop("reasoning")
    tools, usage = request.get("tools"), event.output.usage
    template = partial(tokenizer.apply_chat_template, tools=tools, tokenize=True, return_dict=False)
    tokens, prompt = template(messages), template(messages[:-1], add_generation_prompt=True)
    # The template ends the turn with "<|im_end|>\n", but the server stopped at "<|im_end|>".
    if tokens[-2:] == [tokenizer.eos_token_id, *tokenizer.encode("\n")]:
        tokens = tokens[:-1]
    # Inspect subtracts cached tokens from the input tokens.
    if usage is None or len(prompt) != usage.input_tokens + (usage.input_tokens_cache_read or 0):
        raise ValueError(f"replay prompt has {len(prompt)} tokens, server had {usage}")
    # Generated text can re-tokenize differently, which is close enough to keep.
    if len(tokens) != usage.total_tokens:
        logger.warning("replay has %d tokens, server had %d", len(tokens), usage.total_tokens)
    return cast("list[int]", tokens), len(prompt)


def usable_samples(*, run_dir: Path, full: bool) -> Iterator[tuple[EvalLogInfo, str, ModelEvent]]:
    # "full" also restores the raw model calls, which only the tokenization needs.
    read = partial(read_eval_log_samples, all_samples_required=False)
    for info in list_eval_logs(str(run_dir)):
        for sample in read(info, resolve_attachments="full" if full else False):
            if sample.error is None and (event := _final_event(sample=sample)):
                key = sample.uuid or f"{Path(info.name).stem}-{sample.id}-{sample.epoch}"
                yield info, key, event
