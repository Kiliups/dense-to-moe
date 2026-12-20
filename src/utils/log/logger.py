import logging
import re
import sys
from functools import cache
from pathlib import Path
from typing import Any, TextIO

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress

LOG_TIME_FORMAT = "%H:%M:%S"

logger = logging.getLogger("dense_to_moe")
logger.addHandler(
    RichHandler(log_time_format=LOG_TIME_FORMAT, show_path=False, rich_tracebacks=True)
)
logger.setLevel(logging.INFO)
logger.propagate = False


_TERMINAL_ONLY = re.compile(r"^.*\r|\x1b\[[0-9;]*[A-Za-z]| +$", re.MULTILINE)


class _Tee:
    def __init__(self, *, stream: TextIO, file: TextIO) -> None:
        self._stream = stream
        self._file = file
        self._line = ""  # unfinished, so a carriage return can still overwrite it

    def write(self, text: str) -> int:  # noqa: PLR0917
        done, newline, self._line = (self._line + text).rpartition("\n")
        self._file.write(_TERMINAL_ONLY.sub("", done + newline))
        self._file.flush()
        return self._stream.write(text)

    def __getattr__(self, name: str) -> Any:  # noqa: ANN401, PLR0917
        return getattr(self._stream, name)


def terminal_progress() -> Progress:
    return Progress(console=Console(file=sys.__stderr__), transient=True)


@cache
def log_to(*, path: Path) -> None:
    file = path.open("a")
    sys.stdout = _Tee(stream=sys.stdout, file=file)  # type: ignore[assignment]
    sys.stderr = _Tee(stream=sys.stderr, file=file)  # type: ignore[assignment]
