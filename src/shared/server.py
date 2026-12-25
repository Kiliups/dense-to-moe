import json
import os
import signal
import socket
import subprocess
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.request import urlopen

from shared.architecture import MUSE_GLIMMER
from shared.config import Config
from utils.log import logger, open_log

PORT = 8000
BASE_URL = f"http://localhost:{PORT}/v1"
POLL_SECONDS = 5
STARTUP_SECONDS = 1 * 60 * 60
STOP_SECONDS = 30

DEFAULT_ARGS = [
    "--dtype",
    "bfloat16",
    "--attention-backend",
    "FLASHINFER",
    "--max-num-batched-tokens",
    "8192",
]


@contextmanager
def serve_model(*, config: Config) -> Iterator[None]:
    with socket.socket() as sock:
        if sock.connect_ex(("localhost", PORT)) == 0:
            raise RuntimeError(f"Port {PORT} is already in use")
    log_path = config.log / "server.log"
    logger.info("starting server, output: %s", log_path)
    # Each phase starts its own server, so the later ones append.
    with open_log(path=log_path) as log:
        process = subprocess.Popen(
            _build_command(config=config),
            stdout=log,
            stderr=log,
            cwd=tempfile.gettempdir(),
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + STARTUP_SECONDS
        while not _is_ready():
            if process.poll() is not None:
                tail = "\n".join(log_path.read_text().splitlines()[-20:])
                raise RuntimeError(f"server exited with code {process.returncode}:\n{tail}")
            if time.monotonic() > deadline:
                raise RuntimeError(f"server not ready after {STARTUP_SECONDS} seconds")
            time.sleep(POLL_SECONDS)
        yield
    finally:
        with suppress(ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=STOP_SECONDS)
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def _is_ready() -> bool:
    with suppress(OSError), urlopen(f"{BASE_URL}/models", timeout=POLL_SECONDS):  # noqa: S310
        return True
    return False


def _build_command(*, config: Config) -> list[str]:
    launcher = ["vllm"]
    if config.architecture is MUSE_GLIMMER:
        launcher = ["python", "-m", "muse_moe"]
    command = [
        *launcher,
        "serve",
        config.model,
        "--served-model-name",
        config.name,
        "--port",
        str(PORT),
        "--kv-cache-dtype",
        config.kv,
        "--cpu-offload-gb",
        "0",
        "--offload-group-size",
        "0",
        "--max-model-len",
        str(config.context),
        "--max-num-seqs",
        str(config.parallel),
        "--tensor-parallel-size",
        str(config.tensor_parallel),
        "--reasoning-parser",
        config.architecture.reasoning_parser,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        config.architecture.tool_parser,
        "--trust-remote-code",
        "--language-model-only",
    ]
    command += DEFAULT_ARGS
    if config.tensor_parallel > 1:
        # Splitting an expert across four GPUs would cut its 64-neuron scale groups.
        model = json.loads((Path(config.model) / "config.json").read_text())
        if "num_experts" in model.get("text_config", {}):
            command.append("--enable-expert-parallel")
    command += ["--override-generation-config", json.dumps({"min_p": config.min_p})]
    if config.draft is not None:
        speculative = {
            "method": "mtp",
            "num_speculative_tokens": config.draft,
            "kv_cache_dtype": config.kv,
        }
        if config.draft_model:
            speculative |= {"method": "dflash", "model": config.draft_model}
        command += ["--speculative-config", json.dumps(speculative)]
    return command
