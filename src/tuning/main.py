import asyncio
import json
import os
import re
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from openai import AsyncOpenAI, OpenAIError
from rich.console import Console
from rich.table import Table

from shared.server import BASE_URL, MODEL_NAME, PORT, serve_model
from shared.store import Backend, Store, init_store
from shared.utils import Config, load_module_config, load_profile, logger, prepare_run

CLIENT_TIMEOUT = 60 * 60
CHARS_PER_TOKEN = 16
WARMUP_TOKENS = 64
# How PyTorch, vLLM and llama.cpp report that the GPU memory ran out.
OUT_OF_MEMORY_PATTERN = re.compile(
    r"out.?of.?memory|no available memory|available kv cache memory|free memory on device"
    r"|(failed|unable) to allocate",
    re.IGNORECASE,
)
METRIC_PATTERN = re.compile(r"^(?P<name>[^#\s{]+)(?:\{.*\})?\s+(?P<value>\S+)")
VLLM_DRAFTS = (
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:spec_decode_num_draft_tokens_total",
)


@dataclass(frozen=True)
class Run:
    # (arrival time, tokens generated so far) per chunk
    progress: list[tuple[float, int]]
    timings: dict[str, Any]


def main() -> None:
    store = prepare_run(config=Config.TUNING)
    tuning = load_module_config(config=Config.TUNING)
    tuning |= tuning[store.gpu.value]
    results: list[dict[str, Any]] = []
    options = {name: tuning[name] for name in ("context", "mtp")}
    slot_counts = sorted(tuning["slots"])
    # Like vLLM, llama.cpp shares one KV cache that only has to hold the filled contexts,
    # with one more as headroom for speculative tokens.
    pool = (slot_counts[-1] + 1) * tuning["filled_context"]
    for backend in (Backend(name).value for name in tuning["backends"]):
        for values in product(*options.values()):
            candidate = dict(zip(options, values, strict=True))
            logger.info("%s: %s", backend, _describe(values=candidate))
            _, gpu, profile = load_profile(backend=backend)
            config = profile | candidate | {"slots": slot_counts[-1]}
            run_dir = store.run_dir / "_".join(map(str, [backend, *values]))
            run_dir.mkdir()
            init_store(
                run_dir=run_dir,
                gpu=gpu,
                backend=backend,
                config=config | {"mtp": config.get("mtp") or None},
            )
            pending = list(slot_counts)
            offset = 0
            try:
                with serve_model(pool=pool):
                    while pending:
                        slots = pending[0]
                        measured = asyncio.run(
                            _measure(backend=backend, slots=slots, offset=offset, tuning=tuning)
                        )
                        logger.info("slots=%d %s", slots, _describe(values=measured))
                        result = {"backend": backend, "slots": slots, **candidate, "status": "ok"}
                        _record(store=store, results=results, result=result | measured)
                        offset += 2 * slots
                        pending.pop(0)
            # A configuration that does not fit on the GPU is a result, not a reason to stop.
            except (RuntimeError, OSError, OpenAIError) as error:
                log_path = run_dir / "server.log"
                if reason := _find_out_of_memory(log_path=log_path):
                    failure = {"status": "out of memory", "tps": 0, "error": reason}
                    logger.warning("out of memory: %s", reason)
                else:
                    failure = {"status": "failed", "tps": 0, "error": str(error)}
                    logger.error("failed: %s, see %s", type(error).__name__, log_path)
                for slots in pending:
                    result = {"backend": backend, "slots": slots, **candidate, **failure}
                    _record(store=store, results=results, result=result)
    _print_results(results=results)


def _record(*, store: Store, results: list[dict[str, Any]], result: dict[str, Any]) -> None:
    results.append(result)
    results.sort(key=lambda result: -result["tps"])
    (store.run_dir / "results.json").write_text(json.dumps(results, indent=2))


def _find_out_of_memory(*, log_path: Path) -> str | None:
    if not log_path.exists():
        return None
    lines = log_path.read_text(errors="replace").splitlines()
    return next(
        (line.strip() for line in reversed(lines) if OUT_OF_MEMORY_PATTERN.search(line)), None
    )


def _describe(*, values: dict[str, Any]) -> str:
    return " ".join(f"{name}={value}" for name, value in values.items())


def _print_results(*, results: list[dict[str, Any]]) -> None:
    columns = [name for name in results[0] if name != "error"]
    table = Table(*columns, title="Results, best first")
    for result in results:
        table.add_row(*(str(result.get(column, "")) for column in columns))
    Console().print(table)


async def _measure(
    *, backend: str, slots: int, offset: int, tuning: dict[str, int]
) -> dict[str, Any]:
    # Speculation depends on how predictable the text is, so the prompt must be realistic.
    sources = sorted(Path(os.__file__).parent.glob("*.py"))
    text = "".join(source.read_text() for source in sources)
    tokens = _tokenize(text=text[: tuning["filled_context"] * CHARS_PER_TOKEN])
    size = tuning["filled_context"] - tuning["generated_tokens"]
    # Shifted by a token, so that no request reuses another's prefix cache.
    prompts = [tokens[shift : shift + size] for shift in range(offset, offset + 2 * slots)]
    async with AsyncOpenAI(
        base_url=BASE_URL, api_key="local", timeout=CLIENT_TIMEOUT, max_retries=0
    ) as client:
        # One-time costs like kernel compilation must not count towards the measurement.
        await _generate_all(client=client, prompts=prompts[slots:], max_tokens=WARMUP_TOKENS)
        drafts = _vllm_drafts() if backend == "vllm" else []
        start = time.perf_counter()
        runs = await _generate_all(
            client=client, prompts=prompts[:slots], max_tokens=tuning["generated_tokens"]
        )
        end = time.perf_counter()
    generated = sum(run.progress[-1][1] for run in runs)
    first = min(run.progress[0][0] for run in runs)
    last_first = max(run.progress[0][0] for run in runs)
    before_decode = sum(_generated_by(run=run, moment=last_first) for run in runs)
    measured = {
        "tps": _ratio(numerator=generated, denominator=end - start),
        "prefill_tps": _ratio(numerator=slots * size, denominator=last_first - start),
        "decode_tps": _ratio(numerator=generated, denominator=end - first),
        "decode_only_tps": _ratio(
            numerator=generated - before_decode, denominator=end - last_first
        ),
    }
    if drafts:
        accepted, drafted = (now - then for now, then in zip(_vllm_drafts(), drafts, strict=True))
    else:
        accepted = sum(run.timings.get("draft_n_accepted", 0) for run in runs)
        drafted = sum(run.timings.get("draft_n", 0) for run in runs)
    measured["mtp_acceptance"] = _ratio(numerator=accepted, denominator=drafted)
    return measured


def _generated_by(*, run: Run, moment: float) -> int:
    return max((generated for at, generated in run.progress if at <= moment), default=0)


def _ratio(*, numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 2) if denominator else None


def _vllm_drafts() -> list[float]:
    with urlopen(f"http://localhost:{PORT}/metrics") as response:
        lines = response.read().decode().splitlines()
    matches = [match for line in lines if (match := METRIC_PATTERN.match(line))]
    return [sum(float(m["value"]) for m in matches if m["name"] == name) for name in VLLM_DRAFTS]


async def _generate_all(
    *, client: AsyncOpenAI, prompts: list[list[int]], max_tokens: int
) -> list[Run]:
    return await asyncio.gather(
        *(_generate(client=client, prompt=prompt, max_tokens=max_tokens) for prompt in prompts)
    )


async def _generate(*, client: AsyncOpenAI, prompt: list[int], max_tokens: int) -> Run:
    generated = 0
    progress: list[tuple[float, int]] = []
    timings: dict[str, Any] = {}
    stream = await client.completions.create(
        model=MODEL_NAME,
        prompt=prompt,
        max_tokens=max_tokens,
        stream=True,
        # continuous_usage_stats is a vLLM extension the OpenAI types do not know.
        extra_body={
            "ignore_eos": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        },
    )
    async for chunk in stream:
        generated = chunk.usage.completion_tokens if chunk.usage else generated + 1
        progress.append((time.perf_counter(), generated))
        timings = (chunk.model_extra or {}).get("timings", timings)
    return Run(progress=progress, timings=timings)


def _tokenize(*, text: str) -> list[int]:
    # vLLM reads `prompt` and llama-server reads `content`.
    body = json.dumps({"model": MODEL_NAME, "prompt": text, "content": text}).encode()
    headers = {"Content-Type": "application/json"}
    request = Request(f"http://localhost:{PORT}/tokenize", data=body, headers=headers)
    with urlopen(request) as response:  # noqa: S310
        return json.load(response)["tokens"]


if __name__ == "__main__":
    main()
