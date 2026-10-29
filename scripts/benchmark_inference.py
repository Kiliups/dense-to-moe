import json
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from inspect_evals.hle import hle

from src.inference.server import PORT, ServerConfig, download_model, serve
from src.utils import console, create_run_dir, show_table

MAX_TOKENS = 4096
MODEL = tomllib.loads(Path("config.toml").read_text())["model"]
OPTIONS = tomllib.loads(Path("benchmark.toml").read_text())

CONFIGS = [
    ServerConfig(quant=quant, context=context, slots=slots, kv=kv, draft=0, p_min=0.0)
    for quant in OPTIONS["quant"]
    for kv in OPTIONS["kv"]
    for slots in OPTIONS["slots"]
    for context in OPTIONS["context"]
]
DRAFTS = [
    {"draft": draft, "p_min": p_min} for draft in OPTIONS["draft"] for p_min in OPTIONS["p_min"]
]


def main() -> int:
    messages = [
        {"role": message.role, "content": message.text}
        for message in hle().dataset[0].input
        if not isinstance(message, str)
    ]
    run_dir = create_run_dir(Path("logs/inference"))

    results: dict[ServerConfig, float | str] = {}

    def run(config: ServerConfig) -> float | str:
        results[config] = measure(run_dir / f"{config}.log", messages, config)
        console.print(f"{config}: {results[config]}")
        table = {str(config): result for config, result in results.items()}
        (run_dir / "results.json").write_text(json.dumps(table, indent=2) + "\n")
        return results[config]

    for config in CONFIGS:
        run(config)
    for base in rank_configs(results):
        mtp_failed = False
        for draft_options in DRAFTS:
            for draft_ubatch in OPTIONS["draft_ubatch"]:
                mtp_config = base._replace(**draft_options, draft_ubatch=draft_ubatch)
                result = run(mtp_config)
                if result != "Out of GPU memory":
                    break
            if isinstance(result, str):
                mtp_failed = True
                break
        if not mtp_failed:
            break

    ranked = rank_configs(results)
    show_table(
        "Aggregate decode tokens/s",
        {str(config): result for config, result in (ranked | results).items()},
    )
    if not ranked:
        console.print("All configurations failed")
        return 1
    best = next(iter(ranked))
    console.print(f"Winner: {best!r}")
    return 0


def rank_configs(results: dict[ServerConfig, float | str]) -> dict[ServerConfig, float]:
    speeds = {config: speed for config, speed in results.items() if not isinstance(speed, str)}
    ranked_configs = sorted(
        speeds, key=lambda config: speeds[config] * config.context, reverse=True
    )
    return {config: speeds[config] for config in ranked_configs}


def measure(log: Path, messages: list[dict[str, str]], config: ServerConfig) -> float | str:
    files = download_model(MODEL, config.quant)
    body = {
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "ignore_eos": True,
        "cache_prompt": True,
    }

    def complete(slot: int) -> dict[str, float]:
        for max_tokens in (0, MAX_TOKENS):
            request = Request(
                f"http://127.0.0.1:{PORT}/v1/chat/completions",
                json.dumps(body | {"max_tokens": max_tokens, "id_slot": slot}).encode(),
                {"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=3600) as response:
                timings = json.load(response)["timings"]
        return timings

    try:
        with serve(files, MODEL, log, config), ThreadPoolExecutor(config.slots) as pool:
            timings = list(pool.map(complete, range(config.slots)))
    except (OSError, KeyError, RuntimeError, TimeoutError) as error:
        if "out of memory" in log.read_text().casefold():
            return "Out of GPU memory"
        return f"{type(error).__name__}: {error}"
    cached = sum(timing["cache_n"] for timing in timings)
    processed = sum(timing["prompt_n"] for timing in timings)
    console.print(f"Prompt tokens: {cached} cached, {processed} processed")
    if any(timing["predicted_n"] < MAX_TOKENS for timing in timings):
        return "Incomplete generation"
    return round(sum(timing["predicted_per_second"] for timing in timings), 1)


if __name__ == "__main__":
    raise SystemExit(main())
