import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from shared import MoeConfig
from shared.config import filesystem
from utils.log import logger


@contextmanager
def work_dir(*, config: MoeConfig, destination: Path, required: int) -> Iterator[Path]:
    """Keep transient files on the container's disk if there's room alongside Docker."""
    if config.nfs:
        local = Path(tempfile.gettempdir())
        if (
            filesystem(path=local) not in {"nfs", "nfs4", "tmpfs", "ramfs"}
            and shutil.disk_usage(local).free >= required + 5 * 2**30
        ):
            with tempfile.TemporaryDirectory(dir=local) as work:
                yield Path(work)
            return
        logger.warning("Local scratch unavailable, writing directly to %s", destination)
    yield destination
