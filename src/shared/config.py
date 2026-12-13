import os
import tomllib
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

from utils.log import log_to, logger, print_config

ROOT = Path(__file__).parents[2]
CONFIG_DIR = ROOT / "config"
RUN_STARTED = f"{datetime.now(UTC):%Y-%m-%dT%H-%M-%S}"


class GPU(Enum):
    V100 = "v100"
    H100 = "h100"
    A100 = "a100"


@dataclass(kw_only=True)
class Config:
    log: Path
    data: Path
    gpu: GPU
    model: str
    tensor_parallel: int = 1
    context: int
    kv: str
    parallel: int
    draft: int | None = None
    min_p: float = 0.0


@dataclass(kw_only=True)
class TaskConfig(Config):
    # One limit for every task, or one per task keyed by its builder's name.
    samples: str | int | dict[str, str | int]


@dataclass(kw_only=True)
class BenchmarkConfig(TaskConfig):
    agent_parallel: int | None = None


@dataclass(kw_only=True)
class MoeConfig(TaskConfig):
    experts: int
    expert_width: int
    active_experts: int
    calibration_tokens: int
    error_tokens: int
    router_epochs: int
    layer_epochs: int
    distill_epochs: int

    def __post_init__(self) -> None:
        if self.expert_width <= 0:
            raise ValueError("expert_width must be positive")
        if not 1 <= self.active_experts <= self.experts:
            raise ValueError("active_experts must be between 1 and experts")


def load_config[T: Config](*, config: type[T]) -> T:
    name = config.__name__.removesuffix("Config").lower()
    values = tomllib.loads((CONFIG_DIR / f"{name}.toml").read_text())
    shared = {key: value for key, value in values.items() if key not in {g.value for g in GPU}}
    load_dotenv(ROOT / ".env")
    gpu = GPU(os.environ["GPU"])
    storage = ROOT / os.environ["STORAGE_DIR"]
    run = Path(name, gpu.value, RUN_STARTED)
    log, data = storage / "logs" / run, storage / "data" / run
    log.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    log_to(path=log / "console.log")
    logger.info("commit: %s", os.environ["COMMIT"])
    values = {**shared, **values.get(gpu.value, {})}
    values["model"] = _resolve_model(model=values["model"], storage=storage)
    loaded = config(**values, gpu=gpu, log=log, data=data)
    print_config(config=loaded)
    return loaded


def _resolve_model(*, model: str, storage: Path) -> str:
    pipeline = storage / "data" / "moe" / model / "model"
    for path in (ROOT / Path(model).expanduser(), pipeline):
        if path.is_dir():
            return str(path)
    return snapshot_download(model)
