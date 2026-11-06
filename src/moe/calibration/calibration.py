import random
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from inspect_ai import Task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate

from shared.tasks import TaskRunner
from shared.utils import Config, load_module_config

TERMINAL_LEGO = "PrimeIntellect/Terminal-Lego-15k"


@dataclass(frozen=True)
class CalibrationConfig:
    samples: int
    seed: int


class Calibration(TaskRunner):
    def __init__(self) -> None:
        self._config = CalibrationConfig(**load_module_config(config=Config.CALIBRATION))

    def _tasks(self) -> list[Callable[[], Task]]:
        return [self._open_science, self._swe_smith, self._terminal_lego]

    def _open_science(self) -> Task:
        return self._hf_task(path="nvidia/OpenScience", name="OS-Q3-235B-4", field="input")

    def _swe_smith(self) -> Task:
        return self._hf_task(path="SWE-bench/SWE-smith", field="problem_statement")

    def _terminal_lego(self) -> Task:
        entries = HfApi().list_repo_tree(TERMINAL_LEGO, repo_type="dataset")
        task_dirs = [entry.path for entry in entries if entry.path.startswith("task_")]
        chosen = random.Random(self._config.seed).sample(task_dirs, self._config.samples)  # noqa: S311
        root = snapshot_download(
            TERMINAL_LEGO,
            repo_type="dataset",
            allow_patterns=[f"{task_dir}/instruction.md" for task_dir in chosen],
        )
        samples = [
            Sample(id=task_dir, input=(Path(root) / task_dir / "instruction.md").read_text())
            for task_dir in chosen
        ]
        return Task(name="terminal_lego", dataset=samples, solver=generate())

    def _hf_task(self, *, path: str, field: str, name: str | None = None) -> Task:
        rows = load_dataset(path, name, split="train").filter(bool, input_columns=field)
        prompts = rows.shuffle(seed=self._config.seed).select(range(self._config.samples))[field]
        samples = [Sample(input=prompt) for prompt in prompts]
        return Task(name=path.split("/")[1], dataset=samples, solver=generate())
