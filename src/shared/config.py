import os
import subprocess
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from transformers import AutoConfig

from shared.architecture import ARCHITECTURES, Architecture
from utils.log import log_to, logger, print_config

ROOT = Path(__file__).parents[2]
CONFIG_DIR = ROOT / "config"
RUN_STARTED = f"{datetime.now(UTC):%Y-%m-%dT%H-%M-%S}"


class GPU(Enum):
    H100 = "h100"
    A100 = "a100"


@dataclass(kw_only=True)
class Config:
    log: Path
    data: Path
    gpu: GPU
    name: str
    model: str
    tensor_parallel: int = 1
    context: int
    kv: str
    parallel: int
    draft: int | None = None
    draft_model: str | None = None
    min_p: float = 0.0

    @property
    def architecture(self) -> Architecture:
        return ARCHITECTURES[AutoConfig.from_pretrained(self.model).model_type]


@dataclass(kw_only=True)
class TaskConfig(Config):
    # One limit for every task, or one per task keyed by its builder's name.
    samples: str | int | dict[str, str | int]


@dataclass(kw_only=True)
class BenchmarkConfig(TaskConfig):
    agent_parallel: int | None = None


@dataclass(kw_only=True)
class MoeConfig(TaskConfig):
    agent_parallel: int
    experts: int
    expert_width: int
    active_experts: int
    train_tokens: int
    assistant_weight: float  # relative to prompt and tool output tokens
    router_epochs: int
    joint_routers: bool
    assignment_freeze_fraction: float = 0.1
    distill_epochs: int
    kl_weight: float  # distillation loss on the dense logits
    ce_weight: float  # distillation loss on the tokens the assistant wrote
    benchmark_samples: dict[str, str | int] | None = None  # per task, after the INT4 export

    def __post_init__(self) -> None:
        if not 0 <= self.assignment_freeze_fraction <= 1:
            raise ValueError("assignment_freeze_fraction must be between 0 and 1")


def load_config[T: Config](*, config: type[T], **overrides: Any) -> T:  # noqa: ANN401
    name = config.__name__.removesuffix("Config").lower()
    values = tomllib.loads((CONFIG_DIR / f"{name}.toml").read_text())
    load_dotenv(ROOT / ".env")
    gpu = GPU(os.environ["GPU"])
    if gpu.value not in values:
        raise ValueError(f"{name}.toml has no [{gpu.value}] settings")
    shared = {key: value for key, value in values.items() if key not in {g.value for g in GPU}}
    shared |= shared.pop("training", {})
    if models := shared.pop("models", None):
        shared |= models[shared["model"]]
    values = {**shared, **values[gpu.value], **overrides}
    values["name"] = Path(values["model"]).name.lower()
    storage = ROOT / os.environ["STORAGE_DIR"]
    run = Path(name, gpu.value, RUN_STARTED)
    log, data = storage / "logs" / values["name"] / run, storage / "data" / run
    log.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    log_to(path=log / "console.log")
    logger.info("commit: %s", os.environ["COMMIT"])
    values["model"] = _resolve_model(model=values["model"], storage=storage)
    loaded = config(**values, gpu=gpu, log=log, data=data)
    print_config(config=loaded)
    return loaded


def _resolve_model(*, model: str, storage: Path) -> str:
    pipeline = storage / "data" / "moe" / model / "model"
    for path in (ROOT / Path(model).expanduser(), pipeline):
        if path.is_dir():
            return str(path)
    # One sequential shard writer on NFS. Xet still fetches ranges in parallel.
    filesystem = subprocess.check_output(["stat", "-f", "-c", "%T", storage], text=True)  # noqa: S607
    if filesystem.strip() in {"nfs", "nfs4"}:
        return snapshot_download(model, max_workers=1)
    return snapshot_download(model)
