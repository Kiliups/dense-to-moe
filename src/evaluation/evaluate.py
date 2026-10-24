from enum import Enum
from math import ceil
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

from src.ui import show_benchmark, show_benchmark_result, show_summary


class Benchmark(Enum):
    GDPVAl = "gdp_val"
    TERMINAL_BENCH = "terminal_bench"
    SCICODE = "sci_code"
    GDPPDF = "gdp_pdf"
    HLE = "hle"


def run_benchmark_suite(
    percentage: int, model: str, benchmarks: list[Benchmark] | None = None
) -> None:
    if benchmarks is None:
        benchmarks = list(Benchmark)

    durations: list[tuple[str, float]] = []
    for position, benchmark in enumerate(benchmarks, start=1):
        show_benchmark(benchmark.value, position, len(benchmarks))
        started = perf_counter()
        try:
            run_eval(benchmark, percentage, model)
        except Exception as error:
            show_benchmark_result(benchmark.value, perf_counter() - started, error)
            raise
        elapsed = perf_counter() - started
        durations.append((benchmark.value, elapsed))
        show_benchmark_result(benchmark.value, elapsed)

    show_summary(durations)


def run_eval(benchmark: Benchmark, percentage: int, model: str) -> list[EvalLog]:
    match benchmark:
        case Benchmark.GDPVAl:
            task = gdpval()
        case Benchmark.TERMINAL_BENCH:
            task = terminal_bench_2_1()
        case Benchmark.SCICODE:
            task = scicode()
        case Benchmark.GDPPDF:
            task = task_with(
                gdp_pdf(),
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
            task = hle()

    logs = eval(
        task,
        model=f"openai/{model}",
        limit=ceil(len(task.dataset) * percentage / 100),
        max_samples=1,
        log_dir=f"./logs/{benchmark.value}",
    )
    if not logs or any(log.status != "success" for log in logs):
        raise RuntimeError(
            f"{benchmark.value} did not complete successfully; see its eval logs"
        )
    return logs
