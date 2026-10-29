import argparse
import json
import tomllib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple
from urllib.request import Request, urlopen

from inspect_evals.hle import hle
from rich.progress import Progress, TimeElapsedColumn

from src.inference.server import (
    CONTEXT,
    DRAFT,
    KV,
    P_MIN,
    PORT,
    QUANT,
    SLOTS,
    download_model,
    serve,
)
from src.utils import console, create_run_dir, show_table

QUANTS = ("UD-Q4_K_M", "UD-Q4_K_S", "UD-IQ4_XS")
SEARCH = (
    [{"quant": quant} for quant in QUANTS],
    [
        {"kv": kv, "slots": slots, "context": context}
        for kv in ("q4_0", "q8_0", "f16")
        for slots in (2, 4, 6, 8)
        for context in range(32768, 131073, 32768)
    ],
    [{"draft": draft} for draft in range(5)],
    [{"p_min": p_min} for p_min in (0.0, 0.5, 0.75, 0.9)],
)


class Config(NamedTuple):
    quant: str
    kv: str
    slots: int
    context: int
    draft: int
    p_min: float

    def __str__(self) -> str:
        return (
            f"{self.quant}-kv{self.kv}-slots{self.slots}-ctx{self.context}"
            f"-mtp{self.draft}-p{self.p_min}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Find the fastest llama-server configuration.")
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=3600)
    args = parser.parse_args()

    model = tomllib.loads(Path("config.toml").read_text())["model"]
    messages = [
        {"role": message.role, "content": message.text}
        for message in hle().dataset[0].input
        if not isinstance(message, str)
    ]
    run_dir = create_run_dir(Path("logs/inference"))
    best = Config(QUANT, KV, SLOTS, CONTEXT, DRAFT, P_MIN)
    results: dict[Config, float | str] = {}
    table: dict[str, object] = {}
    with Progress(
        *Progress.get_default_columns(), TimeElapsedColumn(), console=console
    ) as progress:
        task = progress.add_task("", total=sum(map(len, SEARCH)))
        for candidates in SEARCH:
            for candidate in candidates:
                config = best._replace(**candidate)
                if config not in results:
                    progress.update(task, description=str(config))
                    log = run_dir / f"{config}.log"
                    try:
                        results[config] = round(measure(model, log, messages, args, config), 1)
                    except (OSError, KeyError, RuntimeError, TimeoutError) as error:
                        out_of_memory = log.exists() and "out of memory" in log.read_text()
                        results[config] = (
                            "Out of GPU memory"
                            if out_of_memory
                            else f"{type(error).__name__}: {error}"
                        )
                    console.print(f"{config}: {results[config]}")
                    table = {str(config): result for config, result in results.items()}
                    (run_dir / "results.json").write_text(json.dumps(table, indent=2) + "\n")
                progress.advance(task)
            speeds = {
                config: speed for config, speed in results.items() if isinstance(speed, float)
            }
            if speeds:
                best = max(speeds, key=lambda config: speeds[config])
                best = max(
                    (config for config in speeds if config._replace(context=best.context) == best),
                    key=lambda config: config.context,
                )

    show_table("Aggregate decode tokens/s", table)
    if not isinstance(results.get(best), float):
        console.print("All configurations failed")
        return 1
    console.print(f"Winner: {best!r}")
    return 0


def measure(
    model: str, log: Path, messages: list[dict[str, str]], args: argparse.Namespace, config: Config
) -> float:
    files = download_model(model, config.quant)
    draft = config.draft
    options = {
        "--parallel": config.slots,
        "--ctx-size": config.slots * config.context,
        "--fit": "off",
        "--n-gpu-layers": "all",
        "--cache-type-k": config.kv,
        "--cache-type-v": config.kv,
        "--spec-draft-type-k": config.kv,
        "--spec-draft-type-v": config.kv,
        "--spec-type": "draft-mtp" if draft else "none",
        "--spec-draft-model": files.mtp if draft else None,
        "--spec-draft-n-max": draft or None,
        "--spec-draft-p-min": config.p_min if draft else None,
    }
    body = json.dumps(
        {
            "messages": messages,
            "max_tokens": args.tokens,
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
        with urlopen(request, timeout=args.timeout) as response:
            return json.load(response)["timings"]

    with (
        serve(files, model, log, options, args.timeout),
        ThreadPoolExecutor(config.slots) as pool,
    ):
        timings = list(pool.map(complete, range(config.slots)))
    if any(timing["predicted_n"] < args.tokens for timing in timings):
        raise RuntimeError("Incomplete generation")
    return sum(timing["predicted_per_second"] for timing in timings)


if __name__ == "__main__":
    raise SystemExit(main())
