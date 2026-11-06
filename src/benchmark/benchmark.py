import math
from collections.abc import Callable
from dataclasses import dataclass

from inspect_ai import Task, task_with
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver
from inspect_ai.util import sandbox
from inspect_harbor import (
    datacurve_deep_swe_1_1,
    gpqa_diamond,
    openai_mmmlu,
    terminal_bench_2_1,
)

from shared.tasks import TaskRunner
from shared.utils import Config, load_module_config


@dataclass(frozen=True)
class BenchmarkConfig:
    percentage: int
    seed: int
    max_samples: int | None = None


class Benchmark(TaskRunner):
    def __init__(self) -> None:
        self._config = BenchmarkConfig(**load_module_config(config=Config.BENCHMARK))

    def prepare_tasks(self) -> None:
        super().prepare_tasks()
        self._prepared_tasks = [self._limit_samples(task=task) for task in self._prepared_tasks]

    def _limit_samples(self, *, task: Task) -> Task:
        total = len(task.dataset)
        count = min(
            math.ceil(total * self._config.percentage / 100), self._config.max_samples or total
        )
        task.dataset.shuffle(seed=self._config.seed)
        return task_with(task, dataset=task.dataset[:count])

    def _tasks(self) -> list[Callable[[], Task]]:
        # TODO: terminal bench science and Job Bench  # noqa: FIX002, TD002, TD003
        return [terminal_bench_2_1, datacurve_deep_swe_1_1, gpqa_diamond, self._openai_mmmlu]

    def _openai_mmmlu(self) -> Task:
        return task_with(openai_mmmlu(), solver=[generate(), self._write_agent_output()])

    @solver
    def _write_agent_output(self) -> Solver:
        # Inspect calls solvers as solver(state, generate), so these must stay positional.
        async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: ARG001, PLR0917
            await sandbox().write_file("/logs/agent/output.txt", state.output.completion)
            return state

        return solve
