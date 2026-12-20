import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalSample, list_eval_logs, read_eval_log_samples

from shared import MoeConfig
from utils import SEED
from utils.log import logger

EVAL_LIMIT = 16384

type Sample = tuple[str, list[int]]
type Conversations = dict[str, dict[str, list[int]]]


@dataclass(frozen=True)
class Samples:
    train: list[Sample]
    validation: list[Sample]
    test: list[Sample]


def split_samples(*, config: MoeConfig) -> Samples:
    source = _source(config=config)
    conversations = _conversations(source=source)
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


def _source(*, config: MoeConfig) -> Path:
    log, run = config.log, config.calibration_run
    if not run and (log / "inspect").is_dir():
        return log / "inspect"
    runs = (
        path
        for path in log.parents[1].glob("*/*/inspect")
        if (not run or path.parent.name == run) and config.same_model(run=path.parent)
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
) -> tuple[list[Sample], dict[str, dict[str, int]]]:
    limit = EVAL_LIMIT if reserved else budget
    available = {
        task: sum(min(limit, len(conversations[task][id_])) for id_ in ids[reserved:])
        for task, ids in pools.items()
    }
    samples: list[Sample] = []
    selected: dict[str, dict[str, int]] = {}
    remaining = budget
    for task in sorted(available, key=available.__getitem__):
        share = min(available[task], remaining // (len(pools) - len(selected)))
        remaining -= share
        selected[task] = {}
        while share:
            id_ = pools[task].pop()
            tokens = conversations[task].pop(id_)[: min(share, limit)]
            selected[task][id_] = len(tokens)
            samples.append((task, tokens))
            share -= len(tokens)
        logger.info(
            "%s %s: %d conversations, %d tokens",
            split,
            task,
            len(selected[task]),
            sum(selected[task].values()),
        )
    if not samples:
        raise ValueError(f"No {split} samples. Collect more calibration conversations.")
    if remaining:
        logger.warning("%s has %d of %d requested tokens", split, budget - remaining, budget)
    random.Random(SEED).shuffle(samples)  # noqa: S311
    return samples, selected


def _conversations(*, source: Path) -> Conversations:
    conversations: Conversations = defaultdict(dict)
    for entry in list_eval_logs(str(source)):
        for sample in read_eval_log_samples(entry, all_samples_required=False):
            if tokens := _last_call_tokens(sample=sample):
                conversations[entry.task][str(sample.id)] = tokens
    return conversations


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
