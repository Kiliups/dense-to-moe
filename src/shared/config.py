import json
import os
import subprocess
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from functools import cached_property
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
    draft_model: str | None = None
    min_p: float = 0.0

    @cached_property
    def model_type(self) -> str:
        return json.loads((Path(self.model) / "config.json").read_text())["model_type"]

    @property
    def is_muse(self) -> bool:
        return self.model_type in {"muse_glimmer", "muse_glimmer_moe"}

    @property
    def served_name(self) -> str:
        return "muse-glimmer-1.5-30b" if self.is_muse else "qwen3.8-27b"


@dataclass(kw_only=True)
class TaskConfig(Config):
    # One limit for every task, or one per task keyed by its builder's name.
    samples: str | int | dict[str, str | int]


@dataclass(kw_only=True)
class BenchmarkConfig(TaskConfig):
    agent_parallel: int | None = None


@dataclass(kw_only=True)
class MoeConfig(TaskConfig):
    nfs: bool = False
    experts: int
    expert_width: int
    active_experts: int
    calibration_tokens: int
    validation_tokens: int
    error_tokens: int
    router_epochs: int
    layer_epochs: int
    distill_epochs: int
    distill_patience: int
    distill_prefix: int
    top1_weight: float
    margin_weight: float
    reconstruction_routing: bool
    calibration_run: str | None = None
    draft_train_tokens: int = 0
    expert_bits: int | None = None
    quant_epochs: int = 0  # of GSQ per layer, 0 skips quantizing the MoE
    quant_batch_size: int = 0  # calibration sequences per GSQ step
    # GSQ's widths, of which RCO picks one per tensor group if several
    quant_bits: list[int] = field(default_factory=list)
    quant_target_bits: float = 0.0  # RCO's average width of the quantized weights

    def same_model(self, *, run: Path) -> bool:
        marker = run / "model_type"
        # Runs before Muse support were all Qwen.
        return (marker.read_text() if marker.exists() else "qwen3_5") == self.model_type

    def __post_init__(self) -> None:
        if min(self.calibration_tokens, self.validation_tokens, self.error_tokens) <= 0:
            raise ValueError("training, validation and evaluation need positive token budgets")
        if self.distill_patience < 1 or self.distill_prefix < 0:
            raise ValueError("distill_patience must be positive and distill_prefix nonnegative")
        if min(self.top1_weight, self.margin_weight) < 0:
            raise ValueError("loss weights must be nonnegative")
        if self.expert_width <= 0:
            raise ValueError("expert_width must be positive")
        if not 1 <= self.active_experts <= self.experts:
            raise ValueError("active_experts must be between 1 and experts")
        if self.expert_bits not in {None, 4, 8}:
            raise ValueError("expert_bits must be 4 or 8")
        if len(self.quant_bits) > 1 and not (
            min(self.quant_bits) < self.quant_target_bits < max(self.quant_bits)
        ):
            raise ValueError("quant_target_bits must lie between the quant_bits")


def filesystem(*, path: Path) -> str:
    return subprocess.check_output(["stat", "-f", "-c", "%T", path], text=True).strip()  # noqa: S607


def load_config[T: Config](*, config: type[T]) -> T:
    name = config.__name__.removesuffix("Config").lower()
    values = tomllib.loads((CONFIG_DIR / f"{name}.toml").read_text())
    sections = (values, values.pop("models")[values.pop("profile")])
    load_dotenv(ROOT / ".env")
    gpu = GPU(os.environ["GPU"])
    storage = ROOT / os.environ["STORAGE_DIR"]
    run = Path(name, gpu.value, RUN_STARTED)
    log, data = storage / "logs" / run, storage / "data" / run
    log.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    log_to(path=log / "console.log")
    logger.info("commit: %s", os.environ["COMMIT"])
    values = {
        key: value
        for section in sections
        for key, value in (section | section.get(gpu.value, {})).items()
        if key not in {g.value for g in GPU}
    }
    if config is MoeConfig:
        values["nfs"] = filesystem(path=storage) in {"nfs", "nfs4"}
    values["model"] = _resolve_model(
        model=values["model"], storage=storage, nfs=values.get("nfs", False)
    )
    if values.get("draft_model") and (values.get("draft") or values.get("draft_train_tokens")):
        tuned = Path(values["model"]).with_name("dflash")
        values["draft_model"] = (
            str(tuned)
            if tuned.is_dir()
            else _resolve_model(
                model=values["draft_model"], storage=storage, nfs=values.get("nfs", False)
            )
        )
    loaded = config(**values, gpu=gpu, log=log, data=data)
    print_config(config=loaded)
    return loaded


def _resolve_model(*, model: str, storage: Path, nfs: bool = False) -> str:
    pipeline = storage / "data" / "moe" / model / "model"
    for path in (ROOT / Path(model).expanduser(), pipeline):
        if path.is_dir():
            return str(path)
    # One sequential shard writer on NFS. Xet still fetches ranges in parallel.
    return snapshot_download(model, max_workers=1) if nfs else snapshot_download(model)
