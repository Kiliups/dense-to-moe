import atexit
import logging
import re
import subprocess
import sys
import time
from datetime import timedelta
from functools import cache
from pathlib import Path
from typing import IO, Any, TextIO, cast

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import Progress

LOG_TIME_FORMAT = "%H:%M:%S"

# Progress bars and log lines share this console, so a line never lands on an unfinished bar.
_terminal = Console(file=sys.__stdout__)

logger = logging.getLogger("dense_to_moe")
logger.addHandler(
    RichHandler(
        console=_terminal,
        log_time_format=LOG_TIME_FORMAT,
        omit_repeated_times=False,
        show_path=False,
        rich_tracebacks=True,
    )
)
logger.setLevel(logging.INFO)
logger.propagate = False


_TERMINAL_ONLY = re.compile(r"^.*\r|\x1b\[[0-9;]*[A-Za-z]| +$", re.MULTILINE)


class _Tee:
    def __init__(self, *, stream: TextIO, file: IO[str]) -> None:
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


def log_total_time(*, started: float, stage: str) -> None:
    elapsed = timedelta(seconds=round(time.monotonic() - started))
    logger.info("total time after %s: %s", stage, elapsed)


def terminal_progress() -> Progress:
    return Progress(console=_terminal, transient=True)


def open_log(*, path: Path) -> IO[str]:
    """Write through a separate process, because the network share can stall for minutes."""
    with path.open("a") as file:
        writer = subprocess.Popen(
            ["cat"],  # noqa: S607
            stdin=subprocess.PIPE,
            stdout=file,
            text=True,
            start_new_session=True,
        )
    atexit.register(writer.communicate)
    return cast("IO[str]", writer.stdin)


@cache
def log_to(*, path: Path) -> None:
    file = open_log(path=path)
    handler = logging.StreamHandler(file)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-8s %(message)s", LOG_TIME_FORMAT)
    )
    logger.addHandler(handler)
    sys.stdout = _Tee(stream=sys.stdout, file=file)  # type: ignore[assignment]
    sys.stderr = _Tee(stream=sys.stderr, file=file)  # type: ignore[assignment]
