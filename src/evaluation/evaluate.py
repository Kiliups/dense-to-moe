from dataclasses import dataclass
from enum import Enum
from math import ceil
from pathlib import Path
from time import perf_counter

from gdp_pdf.task import gdp_pdf
from inspect_ai import Task, eval, task_with
from inspect_ai.agent import react
from inspect_ai.log import EvalLog
from inspect_ai.model import ContentDocument, ContentText
from inspect_ai.tool import bash, python
from inspect_evals.gdpval import gdpval
from inspect_evals.hle import hle
from inspect_evals.scicode import scicode
from inspect_harbor import terminal_bench_2_1


class Benchmark(Enum):
    GDP_VAL = "gdp_val"
    TERMINAL_BENCH = "terminal_bench"
    SCI_CODE = "sci_code"
    GDP_PDF = "gdp_pdf"
    HLE = "hle"


@dataclass
class BenchmarkResult:
    benchmark: Benchmark
    duration: float
    logs: list[EvalLog]
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(log.status == "success" for log in self.logs)


def create_task(benchmark: Benchmark, judge: str) -> Task:
    # TODO: GDP.pdf and HLE self-judge. Switch to an external judge such as GPT 6 Luna.
    match benchmark:
        case Benchmark.GDP_VAL:
            return gdpval()
        case Benchmark.TERMINAL_BENCH:
            return terminal_bench_2_1()
        case Benchmark.SCI_CODE:
            return scicode()
        case Benchmark.GDP_PDF:
            return _gdp_pdf_with_tools(judge)
        case Benchmark.HLE:
            return task_with(hle(), model_roles={"grader": judge, "grader_2": judge})


def _gdp_pdf_with_tools(judge: str) -> Task:
    task = task_with(
        gdp_pdf(hf_repo="Oitaaa/GDP.pdf", judge_model=judge),
        name="gdp_pdf_tool_enabled",
        solver=react(tools=[bash(), python()]),
        sandbox="docker",
    )
    # Give the agent the task's PDF as a file in its sandbox.
    for sample in task.dataset:
        if isinstance(sample.input, str):
            continue
        for message in sample.input:
            if isinstance(message.content, str):
                continue
            for index, content in enumerate(message.content):
                if isinstance(content, ContentDocument):
                    sample.files = {"document.pdf": content.document}
                    message.content[index] = ContentText(
                        text="The attached PDF is available as document.pdf."
                    )
    return task


def run_benchmark_suite(
    model: str,
    percentage: int,
    run_dir: Path,
    benchmarks: tuple[Benchmark, ...] = tuple(Benchmark),
) -> list[BenchmarkResult]:
    model = f"openai-api/openai/{model}"
    results = []
    for benchmark in benchmarks:
        started = perf_counter()
        try:
            task = create_task(benchmark, judge=model)
            logs = eval(
                task,
                model=model,
                limit=ceil(len(task.dataset) * percentage / 100),
                max_samples=1,
                log_dir=str(run_dir / benchmark.value),
            )
            results.append(BenchmarkResult(benchmark, perf_counter() - started, logs))
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            results.append(BenchmarkResult(benchmark, perf_counter() - started, [], message))
    return results
