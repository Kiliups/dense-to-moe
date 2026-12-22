import json
import time
from collections.abc import Callable
from enum import Enum
from functools import cache
from pathlib import Path
from typing import Any

from inspect_ai._display.plain import display as plain_display
from inspect_ai.log import EvalLog, EvalResults
from inspect_ai.util import ExecResult
from inspect_ai.util._sandbox.docker import docker as inspect_docker
from rich.console import Console
from rich.table import Table

from utils.log.logger import LOG_TIME_FORMAT, logger


@cache
def tidy_inspect_output() -> None:
    # Calibration and benchmarking share a process. Wrap Inspect's Docker calls only once.
    for name in ("compose_build", "compose_pull"):
        setattr(inspect_docker, name, _quiet(compose=getattr(inspect_docker, name)))
    inspect_docker.print = lambda *_: None  # pyright: ignore[reportAttributeAccessIssue]
    plain_display.print = lambda message: print(  # noqa: T201  # pyright: ignore[reportAttributeAccessIssue]
        f"{time.strftime(LOG_TIME_FORMAT)} {message}"
    )


def print_config(*, config: object) -> None:
    table = Table("Key", "Value", title="Config")
    for key, value in vars(config).items():
        table.add_row(key, str(value.value if isinstance(value, Enum) else value))
    Console().print(table)


def report(*, logs: list[EvalLog], skipped: list[str], path: Path) -> bool:
    results = [_summarize(log=log) for log in logs]
    results += [{"task": task, "status": "skipped"} for task in skipped]
    path.write_text(json.dumps(results, indent=2))
    table = Table("Task", "Status", "Samples", "Scores", "Tokens", title="Results")
    for result in results:
        table.add_row(
            result["task"],
            result["status"],
            result.get("samples", ""),
            "\n".join(f"{name}: {value:.3f}" for name, value in result.get("scores", {}).items()),
            str(result.get("tokens", "")),
        )
    Console().print(table)
    logger.info("results: %s", path)
    return all(result["status"] == "success" for result in results)


def _quiet(*, compose: Callable[..., Any]) -> Callable[..., Any]:
    async def run(*args: Any) -> Any:  # noqa: ANN401
        name = args[-1].name.removeprefix("inspect-")
        result = await compose(*args, capture_output=True)
        if isinstance(result, ExecResult) and not result.success:
            logger.error("docker compose for %s failed:\n%s", name, result.stderr)
        return result

    return run


def _summarize(*, log: EvalLog) -> dict[str, Any]:
    results = log.results or EvalResults()
    return {
        "task": log.eval.task,
        "status": log.status,
        "scores": {
            f"{score.name}/{name}": metric.value
            for score in results.scores
            for name, metric in score.metrics.items()
        },
        "samples": f"{results.completed_samples}/{results.total_samples}",
        "tokens": sum(usage.total_tokens for usage in log.stats.model_usage.values()),
        "started_at": log.stats.started_at,
        "completed_at": log.stats.completed_at,
        "error": log.error.message if log.error else None,
        "log": log.location,
    }
