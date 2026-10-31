import atexit
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from rich.console import Console
from rich.table import Table
from rich.text import Text

console = Console()


def log_status(message: str) -> None:
    console.print(Text.assemble((f"{datetime.now():%H:%M:%S} ", "dim"), message))


def show_table(title: str, rows: dict[str, object]) -> None:
    table = Table(title=title, show_header=False, title_justify="left")
    table.add_column(style="bold cyan")
    table.add_column()
    for key, value in rows.items():
        table.add_row(key, str(value))
    console.print(table)


def create_run_dir(base_dir: Path = Path("logs/runs")) -> Path:
    run_dir = base_dir / f"{datetime.now(UTC):%Y-%m-%dT%H-%M-%SZ}-{uuid4().hex[:8]}"
    run_dir.mkdir(parents=True)
    return run_dir


def tee_output(path: Path) -> None:
    read_fd, write_fd = os.pipe()
    tee = subprocess.Popen(["tee", str(path)], stdin=read_fd)
    os.close(read_fd)
    saved_stdout, saved_stderr = os.dup(1), os.dup(2)
    os.dup2(write_fd, 1)
    os.dup2(write_fd, 2)

    def stop() -> None:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_stdout, 1)
        os.dup2(saved_stderr, 2)
        os.close(write_fd)
        tee.wait()

    atexit.register(stop)
