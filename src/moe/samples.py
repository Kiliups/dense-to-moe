import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalSample, list_eval_logs, read_eval_log_samples
from transformers import AutoTokenizer

from shared import MoeConfig
from utils import SEED
from utils.log import logger

EVAL_LIMIT = 8192
TRAIN_LIMIT = 16384
LIMIT_STEP = 1024
# Consecutive samples cover the end, the start and the middle of their conversations.
POSITIONS = (1.0, 0.0, 0.5)

# A task, its token ids and whether the model wrote the token after each of them.
type Sample = tuple[str, list[int], list[bool]]
type Conversations = dict[str, dict[str, tuple[list[int], list[bool]]]]


@dataclass(frozen=True)
class Samples:
    train: list[Sample]
    validation: list[Sample]
    test: list[Sample]


def split_samples(*, config: MoeConfig) -> Samples:
    source = _source(log=config.log, run=config.calibration_run)
    conversations = _conversations(source=source, model=config.model)
    pools = {task: sorted(ids) for task, ids in sorted(conversations.items())}
    for ids in pools.values():
        random.Random(SEED).shuffle(ids)  # noqa: S311
    splits, manifest = {}, {}
    for split, budget, reserved in (
        ("test", config.error_tokens, 2),
        ("validation", config.validation_tokens, 1),
        ("train", config.calibration_tokens, 0),
    ):
        splits[split], manifest[split] = _take(
            split=split,
            budget=budget,
            reserved=reserved,
            conversations=conversations,
            pools=pools,
        )
    manifest = {
        "source": str(source.relative_to(config.log.parents[1])),
        "reconstruction": config.reconstruction_routing,
        **manifest,
    }
    (config.log / "splits.json").write_text(json.dumps(manifest, indent=2))
    return Samples(**splits)


def _source(*, log: Path, run: str | None) -> Path:
    if not run and (log / "inspect").is_dir():
        return log / "inspect"
    runs = (
        path for path in log.parents[1].glob("*/*/inspect") if not run or path.parent.name == run
    )
    if source := max(runs, key=lambda path: path.parent.name, default=None):
        return source
    raise ValueError(f"No calibration found for {run or 'latest run'}")


def _take(
    *,
    split: str,
    budget: int,
    reserved: int,
    conversations: Conversations,
    pools: dict[str, list[str]],
) -> tuple[list[Sample], dict[str, dict[str, tuple[int, int]]]]:
    limit = EVAL_LIMIT if reserved else budget
    available = {
        task: sum(min(limit, len(conversations[task][id_][0])) for id_ in ids[reserved:])
        for task, ids in pools.items()
    }
    samples: list[Sample] = []
    selected: dict[str, dict[str, tuple[int, int]]] = {}
    remaining = budget
    for task in sorted(available, key=available.__getitem__):
        share = min(available[task], remaining // (len(pools) - len(selected)))
        remaining -= share
        # Take the shortest spans that fill the share, to cover as many conversations as possible.
        lengths = [len(conversations[task][id_][0]) for id_ in pools[task][reserved:]]
        span = min(limit, TRAIN_LIMIT)
        while sum(min(span, length) for length in lengths) < share:
            span += LIMIT_STEP
        selected[task] = {}
        while share:
            id_ = pools[task].pop()
            tokens, written = conversations[task].pop(id_)
            size = min(share, span, len(tokens))
            position = POSITIONS[len(selected[task]) % len(POSITIONS)]
            start = int(position * (len(tokens) - size))
            end = start + size
            selected[task][id_] = (start, end)
            samples.append((task, tokens[start:end], written[start:end]))
            share -= size
        logger.info(
            "%s %s: %d conversations, %d tokens",
            split,
            task,
            len(selected[task]),
            sum(end - start for start, end in selected[task].values()),
        )
    if not samples:
        raise ValueError(f"No {split} samples. Collect more calibration conversations.")
    if remaining:
        logger.warning("%s has %d of %d requested tokens", split, budget - remaining, budget)
    random.Random(SEED).shuffle(samples)  # noqa: S311
    return samples, selected


def _conversations(*, source: Path, model: str) -> Conversations:
    tokenizer = AutoTokenizer.from_pretrained(model)
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    conversations: Conversations = defaultdict(dict)
    for entry in list_eval_logs(str(source)):
        for sample in read_eval_log_samples(entry, all_samples_required=False):
            if tokens := _last_call_tokens(sample=sample):
                written = _written_next(tokens=tokens, header=header, end=end)
                conversations[entry.task][str(sample.id)] = tokens, written
    return conversations


def _written_next(*, tokens: list[int], header: list[int], end: int) -> list[bool]:
    written, writing = [], False
    for index, token in enumerate(tokens, start=1):
        if token == end:
            writing = False
        elif tokens[max(0, index - len(header)) : index] == header:
            writing = True
        written.append(writing)
    return written


def _last_call_tokens(*, sample: EvalSample) -> list[int]:
    calls = (
        event.call
        for event in reversed(sample.events)
        if isinstance(event, ModelEvent) and event.call and not event.error
    )
    if (call := next(calls, None)) is None:
        return []
    response = cast("dict[str, Any]", call.response)
    return response["prompt_token_ids"] + response["choices"][0]["token_ids"]
