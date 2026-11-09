import json
import time
import zlib
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, cast

import numpy as np
from transformers import AutoTokenizer

from moe.calibration.model import kv_cache_factory, load_model
from moe.calibration.recorder import Recorder
from moe.calibration.samples import tokenize, usable_samples
from shared.store import get_store
from shared.utils import logger

# Random samples are replayed up to about REPLAY_TOKENS, all with teacher logits, and random
# tokens among them keep their FFN neurons.
REPLAY_TOKENS, NEURON_TOKENS = 10_000_000, 50_000


def _save(*, path: Path, arrays: dict[str, Any]) -> int:
    # One uncompressed file in one go, renamed after so a crash leaves no half capture.
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez(file, allow_pickle=False, **arrays)
        size = file.tell()
    temporary.replace(path)
    return size


def _keep_rates(*, run_dir: Path) -> tuple[float, float, int]:
    # Reads are fast, so a first pass over the logs turns the budgets into keep rates.
    total = sum(
        cast("Any", e.output.usage).total_tokens
        for *_, e in usable_samples(run_dir=run_dir, full=False)
    )
    sample_rate = min(1, REPLAY_TOKENS / max(total, 1))
    neuron_rate = min(1, NEURON_TOKENS / max(min(total, REPLAY_TOKENS), 1))
    logger.info(
        "keep rates of samples %g and neurons %g of %d tokens", sample_rate, neuron_rate, total
    )
    return sample_rate, neuron_rate, total


def _resume(*, path: Path, task: str, tokens_per_task: Counter[str]) -> int:
    """Count an existing capture of an interrupted run towards the totals and return its size."""
    with np.load(path) as capture:
        tokens_per_task[task] += len(capture["token_ids"])
    return path.stat().st_size


class _Progress:
    """Progress towards the expected replayed tokens; the ETA uses this run's speed only."""

    def __init__(self, *, expected: int) -> None:
        self.expected, self.replayed, self.started = expected, 0, time.monotonic()

    def log(self, *, path: Path, tokens: int, done: int) -> None:
        self.replayed += tokens
        eta = max(self.expected - done, 0) * (time.monotonic() - self.started) / self.replayed
        message = "captured %s: %d tokens, %d/%d (%.1f%%), about %.1f h left"
        pct = 100 * done / self.expected
        logger.info(message, path, tokens, done, self.expected, pct, eta / 3600)


def capture_run(*, model: str, kv: str, context: int, run_dir: Path, out_dir: Path) -> int:
    """Capture a seeded random subset of the successful samples and return how many exist."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model)
    recorder = Recorder(llm=(llm := load_model(model=model)))
    new_cache = kv_cache_factory(model=model, llm=llm, kv=kv)
    sample_rate, neuron_rate, total = _keep_rates(run_dir=run_dir)
    captured, stored, tokens_per_task = 0, 0, Counter[str]()
    progress = _Progress(expected=min(total, REPLAY_TOKENS))
    # Writes to the share take minutes, so one thread saves while the next sample replays.
    with ThreadPoolExecutor(max_workers=1) as writer:
        pending: Future[int] = writer.submit(lambda: 0)
        for info, key, event in usable_samples(run_dir=run_dir, full=True):
            # Seeded by the sample, so a resumed run picks the same samples and tokens.
            rng = np.random.default_rng(zlib.crc32(key.encode()))
            if rng.random() >= sample_rate:
                continue
            path = out_dir / f"{key}.npz"
            if path.exists():
                stored += _resume(path=path, task=info.task, tokens_per_task=tokens_per_task)
                captured += 1
                continue
            try:
                tokens, prompt_tokens = tokenize(tokenizer=tokenizer, event=event)
                # The server never held more than its context, so a longer replay is wrong.
                if len(tokens) > context:
                    raise ValueError(f"{len(tokens)} tokens exceed the context {context}")  # noqa: TRY301
                mask = rng.random(len(tokens)) < neuron_rate
                arrays = recorder.replay(tokens=tokens, cache=new_cache(), mask=mask)
            except Exception:  # noqa: BLE001
                logger.exception("sample %s: replay failed", key)
                continue
            # Waiting for the previous write keeps one finished sample in RAM and raises its error.
            stored += pending.result()
            source = {"log": info.name, "task": info.task, "sample": key}
            arrays["active_tokens"] = np.flatnonzero(mask).astype(np.int32)
            arrays["token_ids"] = np.array(tokens, dtype=np.int32)
            arrays["prompt_tokens"] = np.array(prompt_tokens)
            arrays["source"] = np.array(json.dumps(source))
            pending = writer.submit(_save, path=path, arrays=arrays)
            captured += 1
            tokens_per_task[info.task] += len(tokens)
            progress.log(path=path, tokens=len(tokens), done=tokens_per_task.total())
        stored += pending.result()
    run_log = get_store().run_dir
    recorder.log_summary(path=run_log / "capture.md")
    logger.info("tokens: %s, total %d", dict(tokens_per_task), tokens_per_task.total())
    logger.info("captures: %.2f GB", stored / 1e9)
    # Replayed tokens include resumed captures, while the neuron table covers this run only.
    summary = {
        "replayed_tokens": {**tokens_per_task, "total": tokens_per_task.total()},
        "captures": captured,
        "captures_gb": round(stored / 1e9, 2),
    }
    (run_log / "capture.json").write_text(json.dumps(summary, indent=2))
    return captured
