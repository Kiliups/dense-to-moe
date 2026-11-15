import json
import subprocess
from abc import ABC, abstractmethod
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from inspect_ai import Task
from inspect_ai import eval as inspect_eval
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLog, EvalResults, EvalSample, read_eval_log_samples
from inspect_ai.model import ModelInfo, set_model_info
from inspect_ai.util import ComposeConfig
from rich.console import Console
from rich.table import Table

from shared.inspect_output import patch_inspect_output
from shared.server import BASE_URL, MODEL_NAME, serve_model
from shared.store import Backend, get_store
from shared.utils import logger

CLIENT_TIMEOUT = 3 * 60 * 60
PULL_WORKERS = 4


class TaskRunner(ABC):
    _prepared_tasks: list[Task]
    _skipped_tasks: list[str]
    # Inspect's default logs only the first few raw model calls.
    _log_model_api: bool | None = None

    @abstractmethod
    def _tasks(self) -> list[Callable[[], Task]]:
        """Return functions that build the tasks this suite runs."""

    def execute(self) -> None:
        patch_inspect_output()
        logger.info("[1/3] preparing tasks")
        self.prepare_tasks()
        self._pull_images()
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

    def _pull_images(self) -> None:
        images = {
            service.image
            for task in self._prepared_tasks
            for sample in task.dataset
            if (spec := sample.sandbox or task.sandbox) and isinstance(spec.config, ComposeConfig)
            for service in spec.config.services.values()
            if service.image and not service.build
        }
        local = ["docker", "image", "ls", "--format", "{{.Repository}}:{{.Tag}}"]
        images -= set(subprocess.check_output(local, text=True).split())
        logger.info(f"pulling {len(images)} images")
        with ThreadPoolExecutor(max_workers=4) as pool:
            pool.map(lambda image: subprocess.run(["docker", "pull", "-q", image]), images)  # noqa: PLW1510, S607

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
            fail_on_error=False,
            score_on_error=True,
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
