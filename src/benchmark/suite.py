import json
from dataclasses import dataclass
from enum import Enum
from math import ceil
from pathlib import Path

from inspect_ai import Task, eval, task_with
from inspect_ai.dataset import Sample
from inspect_ai.log import EvalLog
from inspect_ai.model import ModelInfo, set_model_info
from inspect_ai.scorer import Score, Scorer, Target, mean, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import ComposeBuild, ComposeService, sandbox
from inspect_evals.gpqa import gpqa_diamond
from inspect_harbor import (
    datacurve_deep_swe_1_1,
    openai_mmmlu,
    terminal_bench_2_1,
    terminal_bench_science,
)
from inspect_harbor._harbor.sandbox_utils import resolve_env_vars
from inspect_harbor._harbor.task import harbor

from src.shared.utils import log_status

CLIENT_TIMEOUT = 3 * 60 * 60
SAMPLE_WORKING_LIMIT = 8 * 60 * 60
SAMPLE_SEED = 42
JOB_BENCH_TASKS = "/opt/job-bench-eval/harbor/tasks"


class Benchmark(Enum):
    TERMINAL_BENCH = "terminal_bench"
    DEEP_SWE = "deep_swe"
    TERMINAL_BENCH_SCIENCE = "terminal_bench_science"
    GPQA = "gpqa_diamond"
    JOB_BENCH = "job_bench"
    MMMLU = "mmmlu"


@dataclass
class BenchmarkResult:
    benchmark: Benchmark
    logs: list[EvalLog]
    error: str | None = None

    @property
    def passed(self) -> bool:
        return self.error is None and all(log.status == "success" for log in self.logs)


@dataclass
class PreparedBenchmarks:
    benchmarks: tuple[Benchmark, ...]
    tasks: dict[Benchmark, Task]
    errors: dict[Benchmark, str]


def create_task(benchmark: Benchmark) -> Task:
    match benchmark:
        case Benchmark.TERMINAL_BENCH:
            return terminal_bench_2_1()
        case Benchmark.DEEP_SWE:
            return datacurve_deep_swe_1_1()
        case Benchmark.TERMINAL_BENCH_SCIENCE:
            task = terminal_bench_science()
            for sample in task.dataset:
                _configure_terminal_bench_science_sandbox(sample)
            return task
        case Benchmark.GPQA:
            return gpqa_diamond()
        case Benchmark.JOB_BENCH:
            task = harbor(path=JOB_BENCH_TASKS, dataset_task_names="main--*")
            for sample in task.dataset:
                _add_job_bench_verifier(sample)
            return task_with(task, scorer=_job_bench_scorer())
        case Benchmark.MMMLU:
            task = openai_mmmlu()
            return task_with(task, solver=[task.solver, _write_agent_output()])


def _configure_terminal_bench_science_sandbox(sample: Sample) -> None:
    assert sample.sandbox is not None and sample.metadata is not None
    config = sample.sandbox.config
    if "default" in config.services:
        return
    environment = sample.metadata["harbor_config"]["environment"]
    env_dir = Path(sample.metadata["task_dir"]) / "environment"
    main = config.services.setdefault("main", ComposeService())
    main.image = main.image or environment["docker_image"]
    if not (main.image or main.build):
        main.build = ComposeBuild(context=str(env_dir))
    main.command = main.command or "tail -f /dev/null"
    main.init = True
    main.environment = resolve_env_vars(environment["env"]) | (main.environment or {})
    main.x_default = True
    for service in config.services.values():
        if service.build is not None:
            if isinstance(service.build, str):
                service.build = ComposeBuild(context=service.build)
            service.build.context = str(env_dir / (service.build.context or "."))


def _add_job_bench_verifier(sample: Sample) -> None:
    assert sample.sandbox is not None and sample.metadata is not None
    config = sample.sandbox.config
    config.volumes = {"output": {}}
    config.services["default"].volumes = ["output:/workspace/output"]
    config.services["verifier"] = ComposeService(
        build=sample.metadata["tests_dir"],
        command="tail -f /dev/null",
        init=True,
        environment=["JUDGE_API_BASE", "JUDGE_MODEL", "JUDGE_API_KEY"],
        volumes=["output:/workspace/output"],
    )


@scorer(metrics=[mean(), stderr()])
def _job_bench_scorer() -> Scorer:
    async def score(state: TaskState, target: Target) -> Score:
        verifier = sandbox("verifier")
        result = await verifier.exec(
            ["/tests/test.sh"], timeout=int(state.metadata["verifier_timeout_sec"])
        )
        if not result.success:
            raise RuntimeError(result.stderr)
        reward = json.loads(await verifier.read_file("/logs/verifier/reward.json"))
        return Score(value=reward["reward"])

    return score


@solver
def _write_agent_output() -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        await sandbox().write_file("/logs/agent/output.txt", state.output.completion)
        return state

    return solve


def prepare_benchmarks(
    percentage: int,
    benchmarks: tuple[Benchmark, ...] = tuple(Benchmark),
) -> PreparedBenchmarks:
    tasks: dict[Benchmark, Task] = {}
    errors: dict[Benchmark, str] = {}
    for benchmark in benchmarks:
        try:
            task = create_task(benchmark)
            task.dataset.shuffle(seed=SAMPLE_SEED)
            limit = ceil(len(task.dataset) * percentage / 100)
            tasks[benchmark] = task_with(task, dataset=task.dataset[:limit])
        except Exception as error:  # noqa: BLE001
            errors[benchmark] = _message(error)
        else:
            log_status(f"Prepared {benchmark.value}: {limit}/{len(task.dataset)} samples")
    return PreparedBenchmarks(benchmarks, tasks, errors)


def run_benchmark_suite(
    model: str,
    slots: int,
    context: int,
    run_dir: Path,
    prepared: PreparedBenchmarks,
) -> list[BenchmarkResult]:
    model = f"openai-api/openai/{model}"
    set_model_info(model, ModelInfo(context_length=context))
    tasks = prepared.tasks
    errors = dict(prepared.errors)
    logs: dict[Benchmark, EvalLog] = {}
    if tasks:
        names = ", ".join(benchmark.value for benchmark in tasks)
        log_status(f"Running evaluation: {names} (up to {slots} concurrent model requests)")
        try:
            results = eval(
                list(tasks.values()),
                model=model,
                max_tasks=len(tasks),
                max_samples=slots,
                max_connections=slots,
                retry_on_error=1,
                score_on_error=True,
                model_args={"client_timeout": CLIENT_TIMEOUT},
                working_limit=SAMPLE_WORKING_LIMIT,
                log_dir=str(run_dir),
                display="plain",
            )
            logs = dict(zip(tasks, results, strict=True))
        except Exception as error:  # noqa: BLE001
            errors |= dict.fromkeys(tasks, _message(error))
    else:
        log_status("No benchmark tasks prepared; skipping evaluation")
    return [
        BenchmarkResult(
            benchmark, [logs[benchmark]] if benchmark in logs else [], errors.get(benchmark)
        )
        for benchmark in prepared.benchmarks
    ]


def _message(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"
