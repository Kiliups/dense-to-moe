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

    def run(config: ServerConfig) -> None:
        results[config] = measure(run_dir / f"{config}.log", messages, config)
        console.print(f"{config}: {results[config]}")
        table = {str(config): result for config, result in results.items()}
        (run_dir / "results.json").write_text(json.dumps(table, indent=2) + "\n")

    for config in CONFIGS:
        run(config)
    best = winner(results)
    if best is not None:
        for draft in DRAFTS:
            run(best._replace(**draft))
        best = winner(results)

    show_table(
        "Aggregate decode tokens/s", {str(config): result for config, result in results.items()}
    )
    if best is None:
        console.print("All configurations failed")
        return 1
    console.print(f"Winner: {best!r}")
    return 0


def winner(results: dict[ServerConfig, float | str]) -> ServerConfig | None:
    speeds = {config: speed for config, speed in results.items() if not isinstance(speed, str)}
    if not speeds:
        return None
    fastest = max(speeds, key=speeds.__getitem__)
    same = [config for config in speeds if config._replace(context=fastest.context) == fastest]
    return max(same, key=lambda config: config.context)


def measure(log: Path, messages: list[dict[str, str]], config: ServerConfig) -> float | str:
    files = download_model(MODEL, config.quant)
    body = json.dumps(
        {
            "messages": messages,
            "max_tokens": MAX_TOKENS,
            "ignore_eos": True,
            "cache_prompt": False,
        }
    ).encode()

    def complete(_: int) -> dict[str, float]:
        request = Request(
            f"http://127.0.0.1:{PORT}/v1/chat/completions",
            body,
            {"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=3600) as response:
            return json.load(response)["timings"]

    try:
        with serve(files, MODEL, log, config), ThreadPoolExecutor(config.slots) as pool:
            timings = list(pool.map(complete, range(config.slots)))
    except (OSError, KeyError, RuntimeError, TimeoutError) as error:
        if "out of memory" in log.read_text():
            return "Out of GPU memory"
        return f"{type(error).__name__}: {error}"
    if any(timing["predicted_n"] < MAX_TOKENS for timing in timings):
        return "Incomplete generation"
    return round(sum(timing["predicted_per_second"] for timing in timings), 1)


if __name__ == "__main__":
    raise SystemExit(main())
