from datetime import datetime
from enum import Enum
from math import ceil
from pathlib import Path
from time import perf_counter

from gdp_pdf.task import gdp_pdf
from inspect_ai import eval, task_with
from inspect_ai.agent import react
from inspect_ai.log import EvalLog
from inspect_ai.model import ContentDocument
from inspect_ai.tool import bash, python
from inspect_evals.gdpval import gdpval
from inspect_evals.hle import hle
from inspect_evals.scicode import scicode
from inspect_harbor import terminal_bench_2_1

from src.report import BenchmarkRun, write_report
from src.ui import show_benchmark, show_benchmark_result


class Benchmark(Enum):
    GDPVAl = "gdp_val"
    TERMINAL_BENCH = "terminal_bench"
    SCICODE = "sci_code"
    GDPPDF = "gdp_pdf"
    HLE = "hle"


def run_benchmark_suite(
    percentage: int,
    model: str,
    run_dir: Path,
    started_at: datetime,
    benchmarks: list[Benchmark] | None = None,
) -> None:
    if benchmarks is None:
        benchmarks = list(Benchmark)

    results: list[BenchmarkRun] = []
    for position, benchmark in enumerate(benchmarks, start=1):
        show_benchmark(benchmark.value, position, len(benchmarks))
        started = perf_counter()
        try:
            run_eval(benchmark, percentage, model, log_dir=run_dir)
        except Exception as error:
            elapsed = perf_counter() - started
            results.append(
                BenchmarkRun(
                    name=benchmark.value,
                    duration=elapsed,
                    error=f"{type(error).__name__}: {error}",
                )
            )
            show_benchmark_result(benchmark.value, elapsed, error)
            continue
        elapsed = perf_counter() - started
        results.append(BenchmarkRun(name=benchmark.value, duration=elapsed))
        show_benchmark_result(benchmark.value, elapsed)
    write_report(run_dir, started_at, model, percentage, results)


def run_eval(
    benchmark: Benchmark, percentage: int, model: str, log_dir: Path
) -> list[EvalLog]:
    model_spec = f"openai-api/openai/{model}"
    match benchmark:
        case Benchmark.GDPVAl:
            task = gdpval()
        case Benchmark.TERMINAL_BENCH:
            task = terminal_bench_2_1()
        case Benchmark.SCICODE:
            task = scicode()
        case Benchmark.GDPPDF:
            # TODO: GDP.pdf and HLE self-judge. Switch to an external judge
            # such as GPT 6 Luna. 
            task = task_with(
                gdp_pdf(judge_model=model_spec),
                name="gdp_pdf_tool_enabled",
                solver=react(tools=[bash(), python()]),
                sandbox="docker",
            )
            for sample in task.dataset:
                if isinstance(sample.input, str):
                    continue
                for message in sample.input:
                    contents = message.content
                    if isinstance(contents, str):
                        continue
                    for content in contents:
                        if isinstance(content, ContentDocument):
                            sample.files = {"document.pdf": content.document}
        case Benchmark.HLE:
            task = task_with(
                hle(),
                model_roles={
                    "grader": model_spec,
                    "grader_2": model_spec,
                },
            )

    logs = eval(
        task,
        model=model_spec,
        limit=ceil(len(task.dataset) * percentage / 100),
        max_samples=1,
        log_dir=str(log_dir / benchmark.value),
    )
    if not logs or any(log.status != "success" for log in logs):
        raise RuntimeError(
            f"{benchmark.value} did not complete successfully; see its eval logs"
        )
    return logs
