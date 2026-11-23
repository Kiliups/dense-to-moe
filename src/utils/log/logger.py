import logging
import sys
from functools import cache
from pathlib import Path
from typing import Any, TextIO

from rich.logging import RichHandler

LOG_TIME_FORMAT = "%H:%M:%S"

logger = logging.getLogger("dense_to_moe")
logger.addHandler(
    RichHandler(log_time_format=LOG_TIME_FORMAT, show_path=False, rich_tracebacks=True)
)
logger.setLevel(logging.INFO)
logger.propagate = False


class _Tee:
    def __init__(self, *, stream: TextIO, file: TextIO) -> None:
        self._stream = stream
        self._file = file

    def write(self, text: str) -> int:  # noqa: PLR0917
        self._file.write(text)
        self._file.flush()
        return self._stream.write(text)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401, PLR0917
        return getattr(self._stream, name)


@cache
def log_to(*, path: Path) -> None:
    file = path.open("a")
    sys.stdout = _Tee(stream=sys.stdout, file=file)  # type: ignore[assignment]
    sys.stderr = _Tee(stream=sys.stderr, file=file)  # type: ignore[assignment]
