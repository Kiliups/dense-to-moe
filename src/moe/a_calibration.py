from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download
from inspect_ai import Task, task_with
from inspect_ai.dataset import FieldSpec, hf_dataset
from inspect_ai.scorer import Score, Scorer, Target, accuracy, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox
from inspect_harbor import swe_rebench_07_2026
from inspect_harbor._harbor.scorer import harbor_scorer
from inspect_harbor._harbor.task import harbor

from shared import MoeConfig, Phase, TaskRunner

FACET_DIR = Path.home() / ".cache" / "facet" / "FACET-Terminal-Tasks"


class Calibration(TaskRunner[MoeConfig]):
    def __init__(self, *, config: MoeConfig) -> None:
        self._config = config
        self._eval_args = {
            "log_model_api": True,
            "extra_body": {"return_token_ids": True},
            "log_buffer": 32,
        }

    def _tasks(self) -> list[Phase]:
        science = Phase(tasks=[self._open_science])
        samples = self._config.samples
        if isinstance(samples, dict) and samples.keys() == {"open_science"}:
            return [science]
        return [
            science,
            Phase(
                tasks=[self._swe_rebench, self._facet_terminal],
                overrides={"parallel": self._config.agent_parallel},
            ),
        ]

    def _swe_rebench(self) -> Task:
        return task_with(swe_rebench_07_2026(), solver=self._agent())

    def _facet_terminal(self) -> Task:
        if not FACET_DIR.is_dir():
            archive = hf_hub_download(
                "FACET-Terminal/FACET-Terminal-Tasks-6k",
                "FACET-Terminal-Tasks.zip",
                repo_type="dataset",
            )
            with ZipFile(archive) as tasks:
                tasks.extractall(FACET_DIR.parent)
            for config in FACET_DIR.glob("*/task.toml"):
                name = f'name = "facet-terminal/{config.parent.name}"'
                config.write_text(config.read_text().replace('name = "FACET-Terminal"', name, 1))
        return task_with(
            harbor(path=FACET_DIR),
            name="facet_terminal",
            solver=self._agent(),
            scorer=_facet_scorer(),
        )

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


@scorer(metrics=[accuracy(), stderr()])
def _facet_scorer() -> Scorer:
    verify = harbor_scorer()
    # Bundled binaries spare verifiers an unreliable download from astral.sh.
    binaries = [Path("/usr/local/bin/uv"), Path("/usr/local/bin/uvx")]

    async def score(state: TaskState, target: Target) -> Score | None:  # noqa: PLR0917
        env = sandbox()
        for binary in binaries:
            await env.write_file(str(binary), binary.read_bytes())
        await env.exec(["chmod", "+x", *map(str, binaries)])
        return await verify(state, target)

    return score
