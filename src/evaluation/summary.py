from datetime import datetime

from inspect_ai.log import EvalLog

from src.evaluation.evaluate import BenchmarkResult


def summarize(title: str, config: dict, results: list[BenchmarkResult]) -> str:
    logs = [log for result in results for log in result.logs]
    passed = sum(result.passed for result in results)
    lines = [
        f"# {title}",
        "",
        f"- **Model:** {config['model']}",
        f"- **Base model:** {config['base_model']}",
        f"- **Sample size:** {config['percentage']}%",
        f"- **Passed:** {passed}/{len(results)}",
        f"- **Duration:** {_duration(logs) / 60:.1f} min",
        f"- **Output tokens/s:** {_tokens_per_second(logs)}",
        "",
        "| Benchmark | Status | Duration | Scores |",
        "| --- | --- | ---: | --- |",
    ]
    for result in results:
        status = "passed" if result.passed else "failed"
        duration = f"{_duration(result.logs) / 60:.1f} min"
        lines.append(
            f"| {result.benchmark.value} | {status} | {duration} | {_scores(result.logs)} |"
        )

    failures = [(result.benchmark.value, _errors(result)) for result in results]
    if any(errors for _, errors in failures):
        lines += ["", "## Errors"]
    for name, errors in failures:
        if errors:
            lines += ["", f"### {name}", "", *(f"- {error}" for error in errors)]
    return "\n".join(lines) + "\n"


def _scores(logs: list[EvalLog]) -> str:
    scores = [
        f"{score.name}.{metric}={value.value:.4g}"
        for log in logs
        if log.results is not None
        for score in log.results.scores
        for metric, value in score.metrics.items()
    ]
    return ", ".join(scores) or "n/a"


def _duration(logs: list[EvalLog]) -> float:
    stats = [log.stats for log in logs if log.stats.started_at and log.stats.completed_at]
    if not stats:
        return 0.0
    started = min(datetime.fromisoformat(stat.started_at) for stat in stats)
    completed = max(datetime.fromisoformat(stat.completed_at) for stat in stats)
    return (completed - started).total_seconds()


def _tokens_per_second(logs: list[EvalLog]) -> str:
    tokens = sum(
        usage.output_tokens
        for log in logs
        for sample in log.samples or []
        for usage in sample.model_usage.values()
    )
    seconds = _duration(logs)
    return f"{tokens / seconds:.1f}" if seconds else "n/a"


def _errors(result: BenchmarkResult) -> list[str]:
    errors = [] if result.error is None else [result.error]
    for log in result.logs:
        if log.error is not None:
            errors.append(_last_line(log.error.traceback))
        for sample in log.samples or []:
            if sample.error is not None:
                errors.append(f"sample {sample.id}: {_last_line(sample.error.traceback)}")
    return list(dict.fromkeys(errors))


def _last_line(traceback: str) -> str:
    return traceback.strip().splitlines()[-1].strip()
