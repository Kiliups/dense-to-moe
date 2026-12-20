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

from shared.config import GPU, Config
from utils.log import logger

PORT = 8000
BASE_URL = f"http://localhost:{PORT}/v1"
POLL_SECONDS = 5
STARTUP_SECONDS = 1 * 60 * 60
STOP_SECONDS = 30

V100_ARGS = [
    "--attention-backend",
    "FLASH_ATTN_V100",
    "--max-num-batched-tokens",
    "4096",
    "--gpu-memory-utilization",
    "0.9",
    "--mixed-prefill-step-latency-ms",
    "0",
    "--block-size",
    "2048",
    "--mamba-block-size",
    "2048",
    "--mamba-cache-mode",
    "align",
    "--enable-prefix-caching",
    "--partial-prefix-cache",
    "--prefix-cache-retention-interval",
    "8192",
    "--limit-mm-per-prompt",
    json.dumps({"image": 0, "video": 0}),
    # INT4 checkpoints need this opt-in kernel, because the default one requires a newer GPU.
    "--kernel-config",
    json.dumps({"layer_execution": {"compressed_tensors_turbomind": True}}),
]

DEFAULT_ARGS = [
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
    with log_path.open("a") as log:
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
    command = [
        "vllm",
        "serve",
        config.model,
        "--served-model-name",
        config.served_name,
        "--port",
        str(PORT),
        # Keep Qwen comparable with V100 runs, which require FP16.
        "--dtype",
        "bfloat16" if config.is_muse and config.gpu is not GPU.V100 else "half",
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
        "muse_glimmer" if config.is_muse else "qwen3",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "muse_glimmer" if config.is_muse else "qwen3_coder",
        "--trust-remote-code",
        "--language-model-only",
    ]
    command += V100_ARGS if config.gpu is GPU.V100 else DEFAULT_ARGS
    if config.tensor_parallel > 1:
        # Splitting a 192-neuron expert across four GPUs would cut its 64-neuron scale groups.
        model = json.loads((Path(config.model) / "config.json").read_text())
        if model.get("model_type") in {"qwen3_5_moe", "muse_glimmer_moe"}:
            command.append("--enable-expert-parallel")
    command += ["--override-generation-config", json.dumps({"min_p": config.min_p})]
    if config.draft is not None:
        speculative = (
            {"method": "dflash", "model": config.draft_model}
            if config.is_muse
            else {"method": "mtp", "kv_cache_dtype": config.kv}
        )
        speculative["num_speculative_tokens"] = config.draft
        if config.gpu is GPU.V100:
            # The drafter's CUDA graphs would take the memory that its full-context KV cache needs.
            speculative["enforce_eager"] = True
        command += ["--speculative-config", json.dumps(speculative)]
    return command
