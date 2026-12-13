import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from inspect_ai.event import ModelEvent
from inspect_ai.log import list_eval_logs, read_eval_log_samples

from shared import MoeConfig
from utils import SEED


def calibration_samples(
    *, config: MoeConfig, held_out: bool = False
) -> list[tuple[str, list[int]]]:
    samples = list(_samples(config=config))
    tasks = {task for task, _ in samples}
    remaining = {
        True: dict.fromkeys(tasks, config.error_tokens // len(tasks)),
        False: dict.fromkeys(tasks, config.calibration_tokens // len(tasks)),
    }
    chosen = []
    for task, tokens in samples:
        # The held out samples come first, since some tasks have fewer tokens than their share.
        held = remaining[True][task] > 0
        if tokens := tokens[: remaining[held][task]]:
            if held == held_out:
                chosen.append((task, tokens))
            remaining[held][task] -= len(tokens)
    random.Random(SEED).shuffle(chosen)  # noqa: S311
    return chosen


def calibration_log(*, config: MoeConfig) -> Path | None:
    """Return the latest calibration's inspect log dir, of any GPU's runs."""
    runs = config.log.parents[1].glob("*/*/inspect")
    return max(runs, key=lambda inspect: inspect.parent.name, default=None)


def _samples(*, config: MoeConfig) -> Iterator[tuple[str, list[int]]]:
    """Yield the tokens of every sample's last model call, which holds the whole conversation."""
    for log in list_eval_logs(str(calibration_log(config=config))):
        for sample in read_eval_log_samples(log, all_samples_required=False):
            calls = [
                event.call
                for event in sample.events
                if isinstance(event, ModelEvent) and event.call and not event.error
            ]
            if calls:
                response = cast("dict[str, Any]", calls[-1].response)
                yield log.task, response["prompt_token_ids"] + response["choices"][0]["token_ids"]
