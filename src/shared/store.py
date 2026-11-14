from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class GPU(Enum):
    H100 = "h100"
    V100 = "v100"
    A100 = "a100"


class Backend(Enum):
    VLLM = "vllm"
    LLAMA = "llama"


@dataclass(frozen=True)
class Store:
    run_dir: Path
    gpu: GPU
    backend: Backend
    model: str
    context: int
    slots: int
    kv: str
    min_p: float
    tensor_parallel: int = 1
    mtp: int | None = None
    p_min: float | None = None


_store: Store | None = None


def init_store(*, run_dir: Path, gpu: str, backend: str, config: dict[str, Any]) -> Store:
    global _store
    _store = Store(
        run_dir=run_dir,
        gpu=GPU(gpu),
        backend=Backend(backend),
        model=config["model"],
        context=config["context"],
        slots=config["slots"],
        tensor_parallel=config.get("tensor_parallel", 1),
        kv=config["kv"],
        min_p=config["min_p"],
        mtp=config.get("mtp"),
        p_min=config.get("p_min"),
    )
    return _store


def get_store() -> Store:
    if _store is None:
        raise RuntimeError("Run store not initialized; call init_store() first")
    return _store
