import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, override

from inspect_ai import Task, task_with
from inspect_ai.agent import Agent, as_solver, react
from inspect_ai.log import EvalLog
from inspect_ai.model import ChatMessage, ChatMessageUser, CompactionEdit, Model
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver
from inspect_ai.tool import ToolInfo, bash, python, update_plan
from inspect_ai.util import sandbox, time_limit
from inspect_harbor import (
    datacurve_deep_swe_1_1,
    gpqa_diamond,
    openai_mmmlu,
    terminal_bench_2_1,
)

from shared.store import GPU, get_store
from shared.tasks import TaskRunner
from shared.utils import Config, load_module_config

AGENT_TASKS = {terminal_bench_2_1.__name__, datacurve_deep_swe_1_1.__name__}
AGENT_TIMEOUT_FACTOR = 8


class _CompactionEdit(CompactionEdit):
    @override
    async def compact(
        self, model: Model, messages: list[ChatMessage], tools: list[ToolInfo]
    ) -> tuple[list[ChatMessage], ChatMessageUser | None]:
        compacted, summary = await super().compact(model, messages, tools)
        if await model.count_tokens(compacted) < await model.count_tokens(messages):
            return compacted, summary
        return await CompactionEdit(keep_tool_inputs=False).compact(model, compacted, tools)


@dataclass(frozen=True)
class BenchmarkConfig:
    percentage: int
    seed: int
    agent_slots: int
    max_samples: int | None = None


def _agent_timeout(*, metadata: dict[str, Any] | None) -> float | None:
    return (metadata or {}).get("harbor_config", {}).get("agent", {}).get("timeout_sec")


def _is_agent_task(*, task: Task) -> bool:
    return task.name.split("/")[-1] in AGENT_TASKS


class Benchmark(TaskRunner):
    def __init__(self) -> None:
        config = load_module_config(config=Config.BENCHMARK)
        gpu_configs = {gpu.value: config.pop(gpu.value) for gpu in GPU}
        self._config = BenchmarkConfig(**config, **gpu_configs[get_store().gpu.value])

    def prepare_tasks(self) -> None:
        super().prepare_tasks()
        self._prepared_tasks = [self._limit_samples(task=task) for task in self._prepared_tasks]
        self._prepared_tasks = [self._with_agent(task=task) for task in self._prepared_tasks]

    def run(self) -> list[EvalLog]:
        # Agent tasks run after the others and with fewer slots.
        agent_tasks = [task for task in self._prepared_tasks if _is_agent_task(task=task)]
        tasks = [task for task in self._prepared_tasks if task not in agent_tasks]
        return [
            *(self._eval(tasks=tasks, slots=get_store().slots) if tasks else []),
            *(self._eval(tasks=agent_tasks, slots=self._config.agent_slots) if agent_tasks else []),
        ]

    def _with_agent(self, *, task: Task) -> Task:
        if not _is_agent_task(task=task):
            return task
        agent = react(
            tools=[bash(timeout=300), python(timeout=300), update_plan()],
            compaction=_CompactionEdit(threshold=0.8),
        )
        return task_with(task, solver=self._limit_agent_time(agent=agent))

    def _limit_samples(self, *, task: Task) -> Task:
        total = len(task.dataset)
        count = min(
            math.ceil(total * self._config.percentage / 100), self._config.max_samples or total
        )
        task.dataset.shuffle(seed=self._config.seed)
        dataset = task.dataset[:count]
        # The longest samples start first so that they don't hold up the end of the run.
        dataset.sort(reverse=True, key=lambda sample: _agent_timeout(metadata=sample.metadata) or 0)
        return task_with(task, dataset=dataset)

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

    @solver
    def _limit_agent_time(self, *, agent: Agent) -> Solver:
        run_agent = as_solver(agent)

        # Inspect still scores a sample whose limit runs out.
        async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: PLR0917
            timeout = _agent_timeout(metadata=state.metadata)
            with time_limit(None if timeout is None else AGENT_TIMEOUT_FACTOR * timeout):
                return await run_agent(state, generate)

        return solve
