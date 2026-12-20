import json
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from shared import MoeConfig
from shared.config import filesystem
from utils.log import logger

DOCKER_RESERVE = 5 * 2**30
SHARED_FILESYSTEMS = {"nfs", "nfs4", "tmpfs", "ramfs"}


def checkpoint_files(*, source: Path, prefix: str = "") -> list[Path]:
    index = source / "model.safetensors.index.json"
    if not index.exists():
        return [source / "model.safetensors"]
    weights = json.loads(index.read_text())["weight_map"]
    return sorted({source / file for name, file in weights.items() if name.startswith(prefix)})


@contextmanager
def scratch_dir(*, config: MoeConfig, fallback: Path, required: int) -> Iterator[Path]:
    if config.nfs:
        local = Path(tempfile.gettempdir())
        if (
            filesystem(path=local) not in SHARED_FILESYSTEMS
            and shutil.disk_usage(local).free >= required + DOCKER_RESERVE
        ):
            with tempfile.TemporaryDirectory(dir=local) as scratch:
                yield Path(scratch)
            return
        logger.warning("Local scratch unavailable, writing directly to %s", fallback)
    yield fallback
