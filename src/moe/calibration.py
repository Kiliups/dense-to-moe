import re
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download
from inspect_ai import Task, task_with
from inspect_ai.dataset import FieldSpec, hf_dataset
from inspect_harbor._harbor.hub import HubClient
from inspect_harbor._harbor.task import harbor

from shared import MoeConfig, Phase, TaskRunner

FACET_DIR = Path.home() / ".cache" / "facet"


class Calibration(TaskRunner[MoeConfig]):
    def __init__(self, *, config: MoeConfig) -> None:
        self._config = config
        self._eval_args = {
            # The replay needs the exact token ids of every model call.
            "log_model_api": True,
            "extra_body": {"return_token_ids": True},
            # Inspect rewrites the growing .eval archive on each flush.
            "log_buffer": 32 if config.nfs else None,
        }

    def _tasks(self) -> list[Phase]:
        return [Phase(tasks=[self._swe_rebench_v2, self._facet_terminal, self._open_science])]

    def _swe_rebench_v2(self) -> Task:
        HubClient.retry_attempts = 6  # Retry individual requests without serializing downloads.
        return task_with(
            harbor(package_name="ibragim-badertdinov/swe-rebench-v2.1-rl", n_tasks=100),
            name="swe_rebench_v2",
            solver=self._agent(),
        )

    def _facet_terminal(self) -> Task:
        if not FACET_DIR.is_dir():
            archive = hf_hub_download(
                "FACET-Terminal/FACET-Terminal-Tasks-6k",
                "FACET-Terminal-Tasks.zip",
                repo_type="dataset",
            )
            zipfile.ZipFile(archive).extractall(FACET_DIR)
        tasks = FACET_DIR / "FACET-Terminal-Tasks"
        for config in tasks.glob("*/task.toml"):
            name = f'name = "facet-terminal/{config.parent.name}"'
            updated, count = re.subn(
                r'^name = "FACET-Terminal"$', name, config.read_text(), flags=re.MULTILINE
            )
            if count:
                config.write_text(updated)
        return task_with(harbor(path=tasks), name="facet_terminal", solver=self._agent())

    def _open_science(self) -> Task:
        return Task(
            name="open_science",
            dataset=hf_dataset(
                "nvidia/OpenScience",
                name="OS-Q3-235B-4",
                split="train",
                sample_fields=FieldSpec(input="input"),
            ),
        )
