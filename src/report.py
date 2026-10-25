from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog, list_eval_logs, read_eval_log
from inspect_ai.scorer import INCORRECT

from src.ui import show_step, show_summary


@dataclass
class BenchmarkRun:
    name: str
    duration: float
    error: str | None = None


def create_run_dir(started_at: datetime, base_dir: Path = Path("logs/runs")) -> Path:
    """Create and return a unique directory for one benchmark suite run."""
    run_id = started_at.strftime("%Y-%m-%dT%H-%M-%SZ")
    run_dir = base_dir / run_id
    suffix = 2
    while run_dir.exists():
        run_dir = base_dir / f"{run_id}-{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    return run_dir


def write_report(
    run_dir: Path,
    started_at: datetime,
    model: str,
    percentage: int,
    results: list[BenchmarkRun],
) -> None:
    """Write a Markdown summary of a benchmark run and show it."""
    runs = [(result, _read_logs(run_dir / result.name)) for result in results]
    rows = [
        (result.name, _passed(result, logs), result.duration, _scores(logs))
        for result, logs in runs
    ]
    failures = {result.name: _failures(result, logs) for result, logs in runs}
    failures = {name: items for name, items in failures.items() if items}
    show_summary(rows, failures)
    tps = _tps([log for _, logs in runs for log in logs])
    report_path = run_dir / "report.md"
    report_path.write_text(
        _markdown(started_at, model, percentage, rows, failures, tps),
        encoding="utf-8",
    )
    show_step(f"Report: {report_path}")


def _markdown(
    started_at: datetime,
    model: str,
    percentage: int,
    rows: list[tuple[str, bool, float, str]],
    failures: dict[str, list[str]],
    tps: float | None,
) -> str:
    passed = sum(ok for _, ok, _, _ in rows)
    lines = [
        "# Benchmark run",
        "",
        f"- **Started:** {started_at:%Y-%m-%d %H:%M:%S %Z}",
        f"- **Model:** {model}",
        f"- **Sample size:** {percentage}%",
        f"- **Passed:** {passed}/{len(rows)}",
        f"- **Average tokens/s:** {'n/a' if tps is None else f'{tps:.1f}'}",
        f"- **Total duration:** {sum(duration for _, _, duration, _ in rows):.1f}s",
        "",
        "| Benchmark | Status | Duration | Scores |",
        "| --- | --- | ---: | --- |",
        *(
            f"| {name} | {'passed' if ok else 'failed'} | {duration:.1f}s | {scores} |"
            for name, ok, duration, scores in rows
        ),
    ]
    if failures:
        lines.extend(["", "## Failures"])
    for name, items in failures.items():
        lines.extend(["", f"### {name}", "", *(f"- {item}" for item in items)])
    return "\n".join(lines) + "\n"


def _read_logs(benchmark_dir: Path) -> list[EvalLog]:
    return [read_eval_log(info) for info in list_eval_logs(str(benchmark_dir))]


def _passed(result: BenchmarkRun, logs: list[EvalLog]) -> bool:
    return (
        result.error is None
        and bool(logs)
        and all(log.status == "success" for log in logs)
    )


def _scores(logs: list[EvalLog]) -> str:
    metrics: list[str] = []
    for log in logs:
        if log.results is None:
            continue
        for score in log.results.scores:
            for name, metric in score.metrics.items():
                label = name if score.name == name else f"{score.name}.{name}"
                metrics.append(f"{label}={metric.value:.4g}")
    return ", ".join(metrics) or "n/a"


def _tps(logs: list[EvalLog]) -> float | None:
    tokens = 0
    seconds = 0.0
    for log in logs:
        for sample in log.samples or []:
            for event in sample.events:
                if not isinstance(event, ModelEvent) or event.call is None:
                    continue
                if (
                    event.error is not None
                    or event.call.time is None
                    or event.output.usage is None
                ):
                    continue
                tokens += event.output.usage.output_tokens
                seconds += event.call.time
    return tokens / seconds if seconds > 0 else None


def _failures(result: BenchmarkRun, logs: list[EvalLog]) -> list[str]:
    lines = [] if result.error is None else [f"error: {result.error}"]
    for log in logs:
        for sample in log.samples or []:
            scores = sample.scores or {}
            if sample.error is not None:
                message = " ".join(sample.error.message.split())
                lines.append(f"sample {sample.id}: {message}")
            elif any(score.value == INCORRECT for score in scores.values()):
                lines.append(f"sample {sample.id}: incorrect")
    return lines
