import sys
import time
from collections.abc import Callable
from typing import Any

from inspect_ai._display.plain import display as plain_display
from inspect_ai.util import ExecResult
from inspect_ai.util._sandbox.docker import docker as inspect_docker
from rich.console import Console
from rich.live import Live

from shared.utils import LOG_TIME_FORMAT, loading_status, logger

# Sandboxes whose images Inspect builds or pulls, shown in place of docker's output.
_building: set[str] = set()
# Not redirecting stdout keeps prints during builds in console.log, whose Tee rich would bypass.
_live = Live(console=Console(file=sys.__stdout__), transient=True, redirect_stdout=False)


def patch_inspect_output() -> None:
    """Adapt Inspect's console output to the run's console.log."""
    # Inspect lets docker print image builds and pulls straight to the terminal.
    for name in ("compose_build", "compose_pull"):
        setattr(inspect_docker, name, _quiet(compose=getattr(inspect_docker, name)))
    # Inspect's plain display prints its progress lines without a time.
    plain_display.print = _timed_print  # type: ignore[attr-defined]


# Inspect calls it as print(message), so the message must stay positional.
def _timed_print(message: str) -> None:  # noqa: PLR0917
    sys.stdout.write(f"{time.strftime(LOG_TIME_FORMAT)} {message}\n")


def _quiet(*, compose: Callable[..., Any]) -> Callable[..., Any]:
    async def run(*args: Any) -> Any:  # noqa: ANN401
        name = args[-1].name.removeprefix("inspect-")  # The sandbox's compose project.
        if not _building:
            _live.get_renderable = loading_status(
                what=lambda: f"building {', '.join(sorted(_building))}"
            )
            _live.start()
        _building.add(name)
        try:
            result = await compose(*args, capture_output=True)
            # Inspect drops docker's reason when a pull fails.
            if isinstance(result, ExecResult) and not result.success:
                logger.error("docker compose for %s failed:\n%s", name, result.stderr)
            return result
        finally:
            _building.discard(name)
            if not _building:
                _live.stop()

    return run
