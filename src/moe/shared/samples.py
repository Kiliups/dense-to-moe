import json
import random
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, cast

from inspect_ai.event import ModelEvent
from inspect_ai.log import list_eval_logs, read_eval_log_samples

from shared import MoeConfig
from utils import SEED
from utils.log import logger

type Samples = list[tuple[str, list[int]]]
type Split = Literal["train", "validation", "test"]
# Bound the influence of a single conversation without losing the long-context signal.
EVAL_LIMIT = 16384


def calibration_samples(*, config: MoeConfig, split: Split = "train") -> Samples:
    # Resolve the source once per run. A concurrent calibration must not change the split.
    return _splits(
        log=config.log,
        run=config.calibration_run,
        reconstruction=config.reconstruction_routing,
        budgets=(config.error_tokens, config.validation_tokens, config.calibration_tokens),
    )[split]


def _source(*, log: Path, run: str | None) -> Path | None:
    if not run and (log / "inspect").is_dir():
        return log / "inspect"
    runs = log.parents[1].glob("*/*/inspect")
    return max(
        (p for p in runs if not run or p.parent.name == run),
        key=lambda p: p.parent.name,
        default=None,
    )


@lru_cache(maxsize=1)
def _splits(
    *, log: Path, run: str | None, reconstruction: bool, budgets: tuple[int, int, int]
) -> dict[str, Samples]:
    source = _source(log=log, run=run)
    if source is None:
        raise ValueError(f"No calibration found for {run or 'latest run'}")
    tasks = _conversations(source=source)
    pools = {task: sorted(data) for task, data in sorted(tasks.items())}
    for ids in pools.values():
        random.Random(SEED).shuffle(ids)  # noqa: S311
    manifest = {}
    splits: dict[str, Samples] = {}
    test, validation, train = budgets
    for split, budget, reserve in (
        ("test", test, 2),
        ("validation", validation, 1),
        ("train", train, 0),
    ):
        limit = EVAL_LIMIT if reserve else budget
        # Reserve whole conversations for later splits, even with an older, small calibration.
        available = {
            task: sum(min(limit, len(tasks[task][i])) for i in ids[reserve:])
            for task, ids in pools.items()
        }
        selected = {}
        samples: Samples = []
        remaining = budget
        for task in sorted(available, key=available.__getitem__):
            # Smallest pools go first so unused tokens are shared among the remaining tasks.
            share = min(available[task], remaining // (len(pools) - len(selected)))
            remaining -= share
            selected[task] = {}
            while share:
                key = pools[task].pop()
                tokens = tasks[task].pop(key)[: min(share, limit)]
                selected[task][key] = len(tokens)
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
        splits[split] = samples
        manifest[split] = selected
    (log / "splits.json").write_text(
        json.dumps(
            {
                "source": str(source.relative_to(log.parents[1])),
                "reconstruction": reconstruction,
                **manifest,
            },
            indent=2,
        )
    )
    return splits


def _conversations(*, source: Path) -> dict[str, dict[str, list[int]]]:
    tasks: dict[str, dict[str, list[int]]] = defaultdict(dict)
    for entry in list_eval_logs(str(source)):
        for sample in read_eval_log_samples(entry, all_samples_required=False):
            # The last successful call contains the entire conversation.
            call = next(
                (
                    e.call
                    for e in reversed(sample.events)
                    if isinstance(e, ModelEvent) and e.call and not e.error
                ),
                None,
            )
            if call:
                response = cast("dict[str, Any]", call.response)
                tokens = response["prompt_token_ids"] + response["choices"][0]["token_ids"]
                if tokens:
                    tasks[entry.task][str(sample.id)] = tokens
    return tasks
