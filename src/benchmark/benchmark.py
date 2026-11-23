from inspect_ai import Task, task_with
from inspect_ai.solver import Generate, Solver, TaskState, generate, solver
from inspect_ai.util import sandbox
from inspect_harbor import (
    datacurve_deep_swe_1_1,
    gpqa_diamond,
    openai_mmmlu,
    terminal_bench_2_1,
)

from shared import BenchmarkConfig, Phase, TaskRunner, load_config


class Benchmark(TaskRunner[BenchmarkConfig]):
    def __init__(self, *, config: BenchmarkConfig | None = None) -> None:
        self._config = config or load_config(config=BenchmarkConfig)

    def _tasks(self) -> list[Phase]:
        agent_parallel = self._config.agent_parallel or self._config.parallel
        return [
            Phase(tasks=[gpqa_diamond, self._openai_mmmlu]),
            Phase(
                tasks=[self._terminal_bench, self._deep_swe],
                overrides={"parallel": agent_parallel},
            ),
        ]

    def _openai_mmmlu(self) -> Task:
        return task_with(openai_mmmlu(), solver=[generate(), self._write_agent_output()])

    def _terminal_bench(self) -> Task:
        return task_with(terminal_bench_2_1(), solver=self._agent())

    def _deep_swe(self) -> Task:
        return task_with(datacurve_deep_swe_1_1(), solver=self._agent())

    @solver
    def _write_agent_output(self) -> Solver:
        async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: ARG001, PLR0917
            await sandbox().write_file("/logs/agent/output.txt", state.output.completion)
            return state

        return solve
