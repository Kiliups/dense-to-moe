import json
import time
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from src.shared.server import PORT, ServerConfig, download_model, gpu_profile, serve
from src.shared.utils import console, create_run_dir, show_table

MAX_TOKENS = 4096
REPEATS = 3


def configurations(options: dict) -> list[ServerConfig]:
    return [
        ServerConfig(
            quant=quant,
            context=context,
            slots=slots,
            kv=kv,
            backend=options.get("backend", "llama.cpp"),
            batched_tokens=batched_tokens,
            memory_utilization=options.get("memory_utilization", 0.9),
            draft=draft,
        )
        for quant in options["quant"]
        for kv in options["kv"]
        for slots in options["slots"]
        for context in options["context"]
        for batched_tokens in options.get("batched_tokens", [8192])
        for draft in (
            [None, *options.get("draft", [])] if options.get("backend") == "vllm" else [None]
        )
    ]


def main() -> int:
    from inspect_evals.hle import hle

    model = tomllib.loads(Path("config.toml").read_text())["model"]
    profiles = tomllib.loads(Path("tuning.toml").read_text())
    profile = gpu_profile(profiles)
    options = profiles[profile]
    drafts = [
        {"draft": draft, "p_min": p_min, "draft_ubatch": draft_ubatch}
        for draft_ubatch in options.get("draft_ubatch", [None])
        for draft in options.get("draft", [])
        for p_min in options.get("p_min", [None])
    ]
    console.print(f"Benchmark profile: {profile}")
    messages = [
        {"role": message.role, "content": message.text}
        for message in hle().dataset[0].input
        if not isinstance(message, str)
    ]
    run_dir = create_run_dir(Path("logs/inference"))

    results: dict[ServerConfig, float | str] = {}

    def run(config: ServerConfig) -> float | str:
        results[config] = measure(run_dir / f"{config}.log", messages, config, model)
        console.print(f"{config}: {results[config]}")
        table = {str(config): result for config, result in results.items()}
        (run_dir / "results.json").write_text(json.dumps(table, indent=2) + "\n")
        return results[config]

    for config in configurations(options):
        run(config)
    for base in list(rank_configs(results)) if options.get("backend") != "vllm" else []:
        mtp_failed = False
        for draft_options in drafts:
            mtp_config = base._replace(**draft_options)
            result = run(mtp_config)
            mtp_failed = isinstance(result, str)
            if mtp_failed:
                break
        if not mtp_failed:
            break

    ranked = rank_configs(results)
    show_table(
        "Aggregate output tokens/s",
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
    if not speeds:
        return {}
    max_speed = max(speeds.values()) or 1.0
    max_context = max(config.context for config in speeds)
    ranked_configs = sorted(
        speeds,
        key=lambda config: (speeds[config] / max_speed + config.context / max_context) / 2,
        reverse=True,
    )
    return {config: speeds[config] for config in ranked_configs}


def measure(
    log: Path, messages: list[dict[str, str]], config: ServerConfig, model: str
) -> float | str:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "ignore_eos": True,
    }
    if config.backend == "llama.cpp":
        payload["cache_prompt"] = True
    body = json.dumps(payload).encode()

    def complete(_: int) -> int:
        request = Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            body,
            {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=3600) as response:
            return json.load(response)["usage"]["completion_tokens"]

    try:
        files = download_model(model, config)
        with serve(files, model, log, config), ThreadPoolExecutor(config.slots) as pool:
            warmup = list(pool.map(complete, range(config.slots)))
            if any(tokens < MAX_TOKENS for tokens in warmup):
                return "Incomplete generation"
            tokens = 0
            started = time.perf_counter()
            for _ in range(REPEATS):
                completed = list(pool.map(complete, range(config.slots)))
                if any(count < MAX_TOKENS for count in completed):
                    return "Incomplete generation"
                tokens += sum(completed)
            elapsed = time.perf_counter() - started
    except (OSError, KeyError, ValueError, RuntimeError, TimeoutError) as error:
        if log.exists() and "out of memory" in log.read_text().casefold():
            return "Out of GPU memory"
        return f"{type(error).__name__}: {error}"
    return round(tokens / elapsed, 1)


if __name__ == "__main__":
    raise SystemExit(main())
