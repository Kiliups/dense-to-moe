import json
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog, EvalResults, EvalSample, read_eval_log_samples
from inspect_ai.model import ModelInfo, set_model_info
from inspect_ai.util import ExecResult
from inspect_ai.util._sandbox.docker import docker as inspect_docker
from rich.console import Console
from rich.live import Live
from rich.table import Table

from shared.server import BASE_URL, MODEL_NAME, serve_model
from shared.store import Backend, get_store
from shared.utils import loading_status, logger

CLIENT_TIMEOUT = 3 * 60 * 60


# Sandboxes whose images Inspect builds or pulls, shown in place of docker's output.
_building: set[str] = set()
# Not redirecting stdout keeps prints during builds in console.log, whose Tee rich would bypass.
_live = Live(console=Console(file=sys.__stdout__), transient=True, redirect_stdout=False)


def _quiet(*, compose: Callable[..., Any]) -> Callable[..., Any]:
    async def run(*args: Any) -> Any:  # noqa: ANN401
        name = args[-1].name.removeprefix("inspect-")  # The sandbox's compose project.
        if not _building:
            _live.get_renderable = loading_status(
                what=lambda: f"building {', '.join(sorted(_building))}"
            )
            _live.start()
        _building.add(name)
        try:
            result = await compose(*args, capture_output=True)
            # Inspect drops docker's reason when a pull fails.
            if isinstance(result, ExecResult) and not result.success:
                logger.error("docker compose for %s failed:\n%s", name, result.stderr)
            return result
        finally:
            _building.discard(name)
            if not _building:
                _live.stop()

    return run


# Inspect lets docker print image builds and pulls straight to the terminal.
for _name in ("compose_build", "compose_pull"):
    setattr(inspect_docker, _name, _quiet(compose=getattr(inspect_docker, _name)))


class TaskRunner(ABC):
    _prepared_tasks: list[Task]
    _skipped_tasks: list[str]
    # Inspect's default logs only the first few raw model calls.
    _log_model_api: bool | None = None

    @abstractmethod
    def _tasks(self) -> list[Callable[[], Task]]:
        """Return functions that build the tasks this suite runs."""

    def execute(self) -> None:
        logger.info("[1/3] preparing tasks")
        self.prepare_tasks()
        logger.info("[2/3] starting server")
        with serve_model():
            logger.info("[3/3] running tasks")
            logs = self.run()
        if not self.report(logs=logs):
            raise SystemExit(1)

    def prepare_tasks(self) -> None:
        self._prepared_tasks = []
        self._skipped_tasks = []
        for build in self._tasks():
            logger.info(f"preparing: {build.__name__}")
            try:
                self._prepared_tasks.append(build())
            except Exception:  # noqa: BLE001
                logger.exception("skipping task %s: failed to build", build.__name__)
                self._skipped_tasks.append(build.__name__)

    def run(self) -> list[EvalLog]:
        if not self._prepared_tasks:
            raise RuntimeError("No tasks left to run; all of them failed to build")
        return self._eval(tasks=self._prepared_tasks, slots=get_store().slots)

    def _eval(self, *, tasks: list[Task], slots: int) -> list[EvalLog]:
        store = get_store()
        if store.backend is Backend.VLLM:
            model = f"vllm/{MODEL_NAME}"
        else:
            model = f"openai-api/local/{MODEL_NAME}"
            set_model_info(model, ModelInfo(context_length=store.context))
        return inspect_eval(
            tasks,
            model=model,
            model_base_url=BASE_URL,
            model_args={"api_key": "local", "client_timeout": CLIENT_TIMEOUT},
            retry_on_error=1,
            log_model_api=self._log_model_api,
            max_tasks=slots,
            max_samples=slots,
            max_connections=slots,
            max_sandboxes=slots,
            log_dir=str(store.run_dir / "logs"),
            display="plain",
        )

    def report(self, *, logs: list[EvalLog]) -> bool:
        results = [_summarize(log=log) for log in logs]
        results += [{"task": task, "status": "skipped"} for task in self._skipped_tasks]
        path = get_store().run_dir / "results.json"
        path.write_text(json.dumps(results, indent=2))
        table = Table("Task", "Status", "Samples", "Scores", "Tokens", "Replay", title="Results")
        for result in results:
            scores = result.get("scores", {})
            table.add_row(
                result["task"],
                result["status"],
                result.get("samples"),
                "\n".join(f"{name}: {value:.3f}" for name, value in scores.items()),
                str(result.get("tokens", "")),
                str(result.get("replay", "")),
            )
        Console().print(table)
        logger.info("results: %s", path)
        return all(result["status"] == "success" for result in results)


def _summarize(*, log: EvalLog) -> dict[str, Any]:
    results = log.results or EvalResults()
    return {
        "task": log.eval.task,
        "status": log.status,
        "samples": f"{results.completed_samples}/{results.total_samples}",
        "scores": {
            f"{score.name}/{name}": metric.value
            for score in results.scores
            for name, metric in score.metrics.items()
        },
        "tokens": sum(usage.total_tokens for usage in log.stats.model_usage.values()),
        # Agents resend their context every turn, so tokens far exceed what a capture replays.
        "replay": sum(
            _replay_tokens(sample=sample)
            for sample in read_eval_log_samples(log.location, all_samples_required=False)
        ),
        "started_at": log.stats.started_at,
        "completed_at": log.stats.completed_at,
        "error": log.error.message if log.error else None,
        "log": log.location,
    }


def _replay_tokens(*, sample: EvalSample) -> int:
    """Return the tokens of the sample's longest model call, which a capture replays."""
    usages = [e.output.usage for e in sample.events if isinstance(e, ModelEvent) and e.output.usage]
    return max((usage.total_tokens for usage in usages), default=0)
