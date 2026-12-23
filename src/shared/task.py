import math
import shutil
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, override

from inspect_ai import Task, task_with
from inspect_ai import eval as inspect_eval
from inspect_ai.agent import as_solver, react
from inspect_ai.log import EvalLog
from inspect_ai.model import (
    ChatMessage,
    ChatMessageUser,
    CompactionEdit,
    Model,
    ModelInfo,
    set_model_info,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolInfo, bash, python, update_plan
from inspect_ai.util import ComposeBuild, ComposeConfig, time_limit
from inspect_harbor._harbor.hub import HubClient
from rich.console import Console
from rich.progress import track

from shared.config import Config, TaskConfig
from shared.server import BASE_URL, MODEL_NAME, serve_model
from utils import SEED
from utils.log import logger, report, tidy_inspect_output

CLIENT_TIMEOUT = 3 * 60 * 60
PULL_WORKERS = 12
PULL_ATTEMPTS = 5
PULL_RETRY_SECONDS = 10
HUB_ATTEMPTS = 12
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


@dataclass
class Phase:
    tasks: list[Callable[[], Task]]
    overrides: dict[str, Any] = field(default_factory=dict)


class TaskRunner[C: TaskConfig](ABC):
    _config: C
    _prepared_tasks: list[tuple[Config, list[Task]]]
    _skipped_tasks: list[str]
    _eval_args: dict[str, Any] | None = None

    @abstractmethod
    def _tasks(self) -> list[Phase]:
        """Return the phases, which run one after another."""

    def execute(self) -> None:
        tidy_inspect_output()
        self._prepare_tasks()
        self._pull_images()
        logs = self.run()
        path = self._config.log / "results.json"
        if not report(logs=logs, skipped=self._skipped_tasks, path=path):
            raise SystemExit(1)

    def _prepare_tasks(self) -> None:
        # A single request that runs out of retries aborts the whole dataset.
        HubClient.retry_attempts = HUB_ATTEMPTS
        self._prepared_tasks = []
        self._skipped_tasks = []
        for phase in self._tasks():
            tasks = []
            for build in phase.tasks:
                logger.info(f"preparing: {build.__name__}")
                try:
                    tasks.append(self._limit_samples(task=build(), name=build.__name__))
                except Exception:  # noqa: BLE001
                    logger.exception("failed to build %s", build.__name__)
                    self._skipped_tasks.append(build.__name__)
            if tasks:
                self._prepared_tasks.append((replace(self._config, **phase.overrides), tasks))

    def _pull_images(self) -> None:
        images = {
            service.image: service.build
            for _, tasks in self._prepared_tasks
            for task in tasks
            for sample in task.dataset
            if (spec := sample.sandbox or task.sandbox) and isinstance(spec.config, ComposeConfig)
            for service in spec.config.services.values()
            if service.image
        }
        with ThreadPoolExecutor(max_workers=PULL_WORKERS) as pool:
            done = pool.map(lambda item: _get_image(image=item[0], build=item[1]), images.items())
            # The progress bar goes to the terminal only, not into console.log.
            for _ in track(
                done,
                description="pulling and building images",
                total=len(images),
                console=Console(file=sys.__stderr__),
                transient=True,
            ):
                pass

    def run(self) -> list[EvalLog]:
        if not self._prepared_tasks:
            raise RuntimeError("No tasks left to run; all of them failed to build")
        model = f"vllm/{MODEL_NAME}"
        set_model_info(model, ModelInfo(context_length=self._config.context))
        logs = []
        local_logs = Path.home() / ".cache" / "inspect-logs" / self._config.log.name
        for number, (config, tasks) in enumerate(self._prepared_tasks, start=1):
            logger.info(f"phase {number}/{len(self._prepared_tasks)}")
            # The server restarts per phase, since its settings may change.
            with serve_model(config=config):
                logs += inspect_eval(
                    tasks,
                    model=model,
                    model_base_url=BASE_URL,
                    model_args={"api_key": "local", "client_timeout": CLIENT_TIMEOUT},
                    retry_on_error=1,
                    fail_on_error=False,
                    score_on_error=True,
                    max_tasks=config.parallel,
                    max_samples=config.parallel,
                    max_connections=config.parallel,
                    max_sandboxes=config.parallel,
                    sandbox_prebuilt=True,
                    log_dir=str(local_logs),
                    display="plain",
                    **(self._eval_args or {}),
                )
        shutil.move(local_logs, self._config.log / "inspect")
        return logs

    def _limit_samples(self, *, task: Task, name: str) -> Task:
        samples = self._config.samples
        if isinstance(samples, dict):
            samples = samples[name.removeprefix("_")]
        count = _sample_count(samples=samples, total=len(task.dataset))
        task.dataset.shuffle(seed=SEED)
        dataset = task.dataset[:count]
        dataset.sort(reverse=True, key=lambda sample: _agent_timeout(metadata=sample.metadata) or 0)
        return task_with(task, dataset=dataset)

    @solver
    def _agent(self) -> Solver:
        run_agent = as_solver(
            react(
                tools=[bash(timeout=300), python(timeout=300), update_plan()],
                compaction=_CompactionEdit(threshold=0.8),
            )
        )

        async def solve(state: TaskState, generate: Generate) -> TaskState:  # noqa: PLR0917
            timeout = _agent_timeout(metadata=state.metadata)
            with time_limit(None if timeout is None else AGENT_TIMEOUT_FACTOR * timeout):
                return await run_agent(state, generate)

        return solve


def _get_image(*, image: str, build: ComposeBuild | str | None) -> None:
    local = ["docker", "image", "inspect", image]
    if subprocess.run(local, capture_output=True, check=False).returncode == 0:
        return
    command = (
        ["docker", "build", "-q", "-t", image, getattr(build, "context", build)]
        if build
        else ["docker", "pull", "-q", image]
    )
    # Docker Hub resets connections when many pulls start at once.
    for attempt in range(1, PULL_ATTEMPTS + 1):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode == 0:
            return
        if attempt < PULL_ATTEMPTS:
            time.sleep(PULL_RETRY_SECONDS * attempt)
    logger.warning("failed to get %s:\n%s", image, result.stderr.strip())


def _sample_count(*, samples: str | int, total: int) -> int:
    if isinstance(samples, str):
        return math.ceil(total * float(samples.removesuffix("%")) / 100)
    return min(samples, total)


def _agent_timeout(*, metadata: dict[str, Any] | None) -> float | None:
    return (metadata or {}).get("harbor_config", {}).get("agent", {}).get("timeout_sec")
