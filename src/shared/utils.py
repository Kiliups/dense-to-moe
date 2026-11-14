import logging
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any, TextIO, cast

from rich.console import Console
from rich.table import Table

from shared.store import Store, init_store

logger = logging.getLogger("dense_to_moe")
LOG_TIME_FORMAT = "%H:%M:%S"


class Config(Enum):
    CALIBRATION = "calibration"
    BENCHMARK = "benchmark"
    TUNING = "tuning"


class Tee:
    def __init__(self, *, stream: TextIO, file: TextIO) -> None:
        self.stream = stream
        self.file = file

    # Callers use the stream interface, so these must stay positional.
    def write(self, text: str) -> int:  # noqa: PLR0917
        self.file.write(text)
        self.file.flush()
        return self.stream.write(text)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401, PLR0917
        return getattr(self.stream, name)


def loading_status(*, what: Callable[[], str]) -> Callable[[], str]:
    """Return a status line with the start time and animated dots."""
    started = time.strftime(LOG_TIME_FORMAT)
    return lambda: f"{started} {what()}{'.' * (int(time.monotonic() * 2) % 4)}"


def prepare_run(*, config: Config) -> Store:
    backend, gpu, merged = load_profile()
    run_dir = Path(f"logs/{config.value}/{gpu}/{datetime.now(UTC):%Y-%m-%dT%H-%M-%S}")
    run_dir.mkdir(parents=True)

    console_log = (run_dir / "console.log").open("w")
    sys.stdout = cast("Any", Tee(stream=sys.stdout, file=console_log))
    sys.stderr = cast("Any", Tee(stream=sys.stderr, file=console_log))
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt=LOG_TIME_FORMAT))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    store = init_store(run_dir=run_dir, gpu=gpu, backend=backend, config=merged)

    settings = {
        "backend": backend,
        "gpu": store.gpu.value,
        "model": store.model,
        "context": store.context,
        "slots": store.slots,
        "tensor_parallel": store.tensor_parallel,
        "kv": store.kv,
        "min_p": store.min_p,
        "mtp": store.mtp,
        "p_min": store.p_min,
    }
    _print_settings(title="Configuration", settings=settings)

    return store


def load_profile(*, backend: str | None = None) -> tuple[str, str, dict[str, Any]]:
    configuration = tomllib.loads(Path("config/config.toml").read_text())
    selected: str = backend or configuration["backend"]
    profiles = configuration[selected]
    gpu = _gpu_profile(profiles=profiles)
    return selected, gpu, configuration | profiles | profiles[gpu]


def load_module_config(*, config: Config) -> dict[str, Any]:
    values = tomllib.loads(Path(f"config/{config.value}.toml").read_text())
    _print_settings(title=f"{config.value.capitalize()} config", settings=_flatten(values=values))
    return values


def _print_settings(*, title: str, settings: dict[str, Any]) -> None:
    table = Table("Setting", "Value", title=title)
    for setting, value in settings.items():
        table.add_row(setting, str(value))
    Console().print(table)


def _flatten(*, values: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, dict):
            flat |= _flatten(values=value, prefix=f"{prefix}{key}.")
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def _gpu_profile(*, profiles: dict[str, Any]) -> str:
    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    gpu = subprocess.check_output(query, text=True).splitlines()[0].strip()
    for profile in profiles:
        if profile.lower() in gpu.lower():
            return profile
    raise ValueError(f"No profile matches GPU {gpu!r}")
