import asyncio
import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from inspect_ai import Task, task_with
from inspect_ai.agent import react
from inspect_ai.dataset import Sample
from inspect_ai.model import CompactionEdit
from inspect_ai.solver import generate
from inspect_ai.tool import bash, python, update_plan
from inspect_ai.util import ComposeBuild
from inspect_harbor import gpqa_diamond, harbor, swe_bench_swe_smith
from inspect_harbor._harbor.hub import resolve_hub_dataset

from shared.tasks import TaskRunner
from shared.utils import Config, load_module_config

SWE_SMITH = "swe-bench/swe-smith@latest"
TERMINAL_LEGO = "PrimeIntellect/Terminal-Lego-15k"
# Any GPQA task, since they all share one environment.
GPQA_TASK = "gpqa-diamond/0"
TERMINAL_LEGO_DIR = Path.home() / ".cache/huggingface/terminal-lego"


@dataclass(frozen=True)
class CalibrationConfig:
    samples: dict[str, int]
    seed: int
    contribution_threshold: float
    activation_tokens: int
    shared_threshold: float
    expert_candidates: list[int]
    expert_coverage: float


class Calibration(TaskRunner):
    # The capture replays the raw requests.
    _log_model_api = True

    def __init__(self) -> None:
        self.config = CalibrationConfig(**load_module_config(config=Config.CALIBRATION))

    def _tasks(self) -> list[Callable[[], Task]]:
        return [self._open_science, self._swe_smith, self._terminal_lego]

    def _open_science(self) -> Task:
        task = self._hf_task(
            path="nvidia/OpenScience",
            name="OS-Q3-235B-4",
            field="input",
            samples=self.config.samples["open_science"],
        )
        # GPQA runs as a Harbor task, so this uses the same agent, tools and environment.
        agent = react(
            tools=[bash(timeout=300), python(timeout=300), update_plan()],
            compaction=CompactionEdit(),
        )
        sandbox = gpqa_diamond(dataset_task_names=[GPQA_TASK]).dataset[0].sandbox
        return task_with(task, solver=agent, sandbox=sandbox)

    def _swe_smith(self) -> Task:
        # Listing the hub dataset is cheap, so only the chosen tasks get downloaded.
        metadata = asyncio.run(resolve_hub_dataset(SWE_SMITH))
        chosen = self._choose(names=[ref.slug for ref in metadata.task_refs], task="swe_smith")
        return task_with(swe_bench_swe_smith(dataset_task_names=chosen), name="swe_smith")

    def _terminal_lego(self) -> Task:
        entries = HfApi().list_repo_tree(TERMINAL_LEGO, repo_type="dataset")
        task_dirs = [entry.path for entry in entries if entry.path.startswith("task_")]
        chosen = self._choose(names=task_dirs, task="terminal_lego")
        # The tasks are Harbor tasks, so they run in their own environment like the benchmark.
        root = snapshot_download(
            TERMINAL_LEGO,
            repo_type="dataset",
            allow_patterns=[f"{task_dir}/*" for task_dir in chosen],
            local_dir=TERMINAL_LEGO_DIR,
        )
        task = harbor(path=root, dataset_task_names=chosen)
        # The tasks name a docker_image that is on no registry, so Harbor skips the build and
        # Inspect tries to pull it. Build it from the task's Dockerfile instead.
        for sample in task.dataset:
            if sample.sandbox:
                task_dir = Path(root, str(sample.id))
                context = task_dir / "environment"
                # The Dockerfiles copy task_file, but the dataset drops it when it is empty.
                (context / "task_file").mkdir(exist_ok=True)
                # Some test.sh put the shebang below canary comments, so sh runs them and fails.
                test_sh = task_dir / "tests" / "test.sh"
                if not (text := test_sh.read_text()).startswith("#!"):
                    test_sh.write_text(f"#!/bin/bash\n{text}")
                sample.sandbox.config.services["default"].build = ComposeBuild(context=str(context))
        return task_with(task, name="terminal_lego")

    def _choose(self, *, names: list[str], task: str) -> list[str]:
        return random.Random(self.config.seed).sample(names, self.config.samples[task])  # noqa: S311

    def _hf_task(self, *, path: str, field: str, samples: int, name: str | None = None) -> Task:
        rows = load_dataset(path, name, split="train").filter(bool, input_columns=field)
        prompts = rows.shuffle(seed=self.config.seed).select(range(samples))[field]
        dataset = [Sample(input=prompt) for prompt in prompts]
        return Task(name=path.split("/")[1], dataset=dataset, solver=generate())
