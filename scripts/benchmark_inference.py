import json
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from inspect_evals.hle import hle

from src.inference.server import PORT, ServerConfig, download_model, serve
from src.utils import console, create_run_dir, show_table

MAX_TOKENS = 2048
MODEL = tomllib.loads(Path("config.toml").read_text())["model"]
QUANTS = ("UD-Q4_K_M", "UD-Q4_K_S", "UD-IQ4_XS")

SEARCH = (
    [{"quant": quant} for quant in QUANTS],
    [
        {"kv": kv, "slots": slots, "context": context}
        for kv in ("q4_0", "q8_0")
        for slots in (2, 3, 4)
        for context in range(65_536, 163_841, 32768)
    ],
    [{"draft": draft} for draft in range(5)],
    [{"p_min": p_min} for p_min in (0.0, 0.25, 0.5, 0.75, 0.9)],
)


def main() -> int:
    messages = [
        {"role": message.role, "content": message.text}
        for message in hle().dataset[0].input
        if not isinstance(message, str)
    ]
    run_dir = create_run_dir(Path("logs/inference"))

    results: dict[ServerConfig, float | str] = {}
    table: dict[str, object] = {}

    best = ServerConfig(quant=QUANTS[0], context=65_536, slots=2, kv="q4_0", draft=0, p_min=0.0)

    for candidates in SEARCH:
        for candidate in candidates:
            config = best._replace(**candidate)
            if not config.draft:
                config = config._replace(p_min=0.0)
            if config not in results:
                results[config] = measure(run_dir / f"{config}.log", messages, config)
                console.print(f"{config}: {results[config]}")
                table = {str(config): result for config, result in results.items()}
                (run_dir / "results.json").write_text(json.dumps(table, indent=2) + "\n")
        speeds = {config: speed for config, speed in results.items() if not isinstance(speed, str)}
        if speeds:
            fastest = max(speeds, key=speeds.__getitem__)
            same = [
                config for config in speeds if config._replace(context=fastest.context) == fastest
            ]
            best = max(same, key=lambda config: config.context)

    show_table("Aggregate decode tokens/s", table)
    if isinstance(results.get(best, ""), str):
        console.print("All configurations failed")
        return 1
    console.print(f"Winner: {best!r}")
    return 0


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
