from dataclasses import dataclass
from enum import Enum
from importlib.resources import files
from math import ceil
from pathlib import Path

from gdp_pdf.task import gdp_pdf
from inspect_ai import Task, eval, task_with
from inspect_ai.agent import as_solver, react
from inspect_ai.log import EvalLog
from inspect_ai.model import CompactionEdit, ContentDocument, ContentText, ModelInfo, set_model_info
from inspect_ai.tool import bash, python
from inspect_ai.util import TokenLimit
from inspect_evals.gdpval import gdpval
from inspect_evals.hle import hle
from inspect_evals.scicode import scicode
from inspect_harbor import terminal_bench_2_1

from src.inference.server import SLOTS

CONTEXT_LIMIT = 65536
MAX_TOKENS = 32768
CLIENT_TIMEOUT = 1 * 60 * 60
SAMPLE_TOKEN_LIMIT = TokenLimit(tokens=128_000, type="output")
SAMPLE_WORKING_LIMIT = 4 * 60 * 60


class Benchmark(Enum):
    GDP_VAL = "gdp_val"
    TERMINAL_BENCH = "terminal_bench"
    SCI_CODE = "sci_code"
    GDP_PDF = "gdp_pdf"
    HLE = "hle"


@dataclass
class BenchmarkResult:
    benchmark: Benchmark
    logs: list[EvalLog]
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(log.status == "success" for log in self.logs)


def create_task(benchmark: Benchmark, judge: str) -> Task:
    # TODO: GDP.pdf and HLE self-judge. Switch to an external judge such as GPT 6 Luna.
    match benchmark:
        case Benchmark.GDP_VAL:
            return gdpval(
                solver=as_solver(
                    react(
                        prompt=None,
                        tools=[bash(180), python(180)],
                        submit=False,
                        compaction=CompactionEdit(),
                    )
                )
            )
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
        solver=react(tools=[bash(), python()], compaction=CompactionEdit()),
        sandbox=("docker", str(files("inspect_evals.gdpval") / "Dockerfile")),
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
    set_model_info(model, ModelInfo(context_length=CONTEXT_LIMIT))
    tasks: dict[Benchmark, Task] = {}
    errors: dict[Benchmark, str] = {}
    for benchmark in benchmarks:
        try:
            task = create_task(benchmark, judge=model)
            limit = ceil(len(task.dataset) * percentage / 100)
            tasks[benchmark] = task_with(task, dataset=task.dataset[:limit])
        except Exception as error:
            errors[benchmark] = _message(error)

    logs: dict[Benchmark, EvalLog] = {}
    try:
        results = eval(
            list(tasks.values()),
            model=model,
            max_tasks=len(tasks),
            max_samples=SLOTS,
            max_connections=SLOTS,
            retry_on_error=1,
            score_on_error=True,
            max_tokens=MAX_TOKENS,
            model_args={"client_timeout": CLIENT_TIMEOUT},
            token_limit=SAMPLE_TOKEN_LIMIT,
            working_limit=SAMPLE_WORKING_LIMIT,
            log_dir=str(run_dir),
            display="log",
            log_level="info",
        )
        logs = dict(zip(tasks, results, strict=True))
    except Exception as error:
        errors |= dict.fromkeys(tasks, _message(error))
    return [
        BenchmarkResult(
            benchmark, [logs[benchmark]] if benchmark in logs else [], errors.get(benchmark)
        )
        for benchmark in benchmarks
    ]


def _message(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"
