import math
from collections.abc import Callable
from dataclasses import dataclass

from inspect_ai import Task, task_with
from inspect_ai.log import EvalLog
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver
from inspect_ai.util import sandbox
from inspect_harbor import (
    datacurve_deep_swe_1_1,
    gpqa_diamond,
    openai_mmmlu,
    terminal_bench_2_1,
)

from shared.store import GPU, get_store
from shared.tasks import TaskRunner
from shared.utils import Config, load_module_config


@dataclass(frozen=True)
class BenchmarkConfig:
    percentage: int
    seed: int
    agent_slots: int
    max_samples: int | None = None


class Benchmark(TaskRunner):
    def __init__(self) -> None:
        config = load_module_config(config=Config.BENCHMARK)
        gpu_configs = {gpu.value: config.pop(gpu.value) for gpu in GPU}
        self._config = BenchmarkConfig(**config, **gpu_configs[get_store().gpu.value])

    def prepare_tasks(self) -> None:
        super().prepare_tasks()
        self._prepared_tasks = [self._limit_samples(task=task) for task in self._prepared_tasks]

    def run(self) -> list[EvalLog]:
        # Agent tasks run after the others and with fewer slots.
        agent_names = {build.__name__ for build in (terminal_bench_2_1, datacurve_deep_swe_1_1)}
        agent_tasks = [
            task for task in self._prepared_tasks if task.name.split("/")[-1] in agent_names
        ]
        tasks = [task for task in self._prepared_tasks if task not in agent_tasks]
        return [
            *(self._eval(tasks=tasks, slots=get_store().slots) if tasks else []),
            *(self._eval(tasks=agent_tasks, slots=self._config.agent_slots) if agent_tasks else []),
        ]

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
