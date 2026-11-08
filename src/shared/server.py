import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from rich.console import Console
from rich.live import Live

from shared.store import GPU, Backend, Store, get_store
from shared.utils import LOG_TIME_FORMAT, logger

MODEL_NAME = "qwen3.8-27b"
PORT = 8000
BASE_URL = f"http://localhost:{PORT}/v1"
POLL_SECONDS = 30
STARTUP_SECONDS = 1 * 60 * 60

V100_ARGS = [
    "--attention-backend",
    "FLASH_ATTN_V100",
    # The prefill and cache settings follow the 1Cat release profile.
    "--max-num-batched-tokens",
    "4096",
    # Leaves some headroom for long prefill, while MTP still fits with the full context.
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
# FlashAttention 3 needs BF16 output with an FP8 KV cache, but the runs stay in FP16.
H100_ARGS = ["--attention-backend", "FLASHINFER"]


def _download_model(*, store: Store) -> None:
    repo, patterns = store.model, None
    if store.backend is Backend.LLAMA:
        repo, quantization = store.model.split(":")
        patterns = [f"*{quantization}*.gguf"]
        if store.mtp is not None:
            patterns.append("*mtp-*.gguf")
    try:
        snapshot_download(repo, allow_patterns=patterns, local_files_only=True)
    except LocalEntryNotFoundError:
        logger.info("downloading model")
        snapshot_download(repo, allow_patterns=patterns)
        sys.stderr.write("\n")


@contextmanager
def serve_model(*, pool: int | None = None) -> Iterator[None]:
    store = get_store()
    _download_model(store=store)
    command = (
        _build_vllm_command(store=store)
        if store.backend is Backend.VLLM
        else _build_llama_command(store=store, pool=pool)
    )
    with socket.socket() as sock:
        if sock.connect_ex(("localhost", PORT)) == 0:
            raise RuntimeError(f"Port {PORT} is already in use")
    log_path = store.run_dir / "server.log"
    logger.info("server output: %s", log_path)
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=log,
            cwd=tempfile.gettempdir(),
            start_new_session=True,
        )
    try:
        _wait_for_server(process=process, log_path=log_path)
        yield
    finally:
        _stop_server(process=process)


def _stop_server(*, process: subprocess.Popen[bytes]) -> None:
    with suppress(ProcessLookupError, subprocess.TimeoutExpired):
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=POLL_SECONDS)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def _wait_for_server(*, process: subprocess.Popen[bytes], log_path: Path) -> None:
    deadline = time.monotonic() + STARTUP_SECONDS
    started = time.strftime(LOG_TIME_FORMAT)

    def status() -> str:
        return f"{started} server loading{'.' * (int(time.monotonic() * 2) % 4)}"

    console = Console(file=sys.__stdout__)
    with Live(get_renderable=status, console=console, transient=True, refresh_per_second=4):
        while process.poll() is None:
            if time.monotonic() > deadline:
                raise RuntimeError(f"Server not ready after {STARTUP_SECONDS} seconds")
            with suppress(OSError), urlopen(f"{BASE_URL}/models", timeout=POLL_SECONDS):  # noqa: S310
                return
            time.sleep(POLL_SECONDS)
    tail = "\n".join(log_path.read_text().splitlines()[-20:])
    raise RuntimeError(f"Server exited with code {process.returncode}:\n{tail}")


def _build_vllm_command(*, store: Store) -> list[str]:
    command = [
        "vllm",
        "serve",
        store.model,
        "--served-model-name",
        MODEL_NAME,
        "--port",
        str(PORT),
        # The V100 has no BF16, so both GPUs use FP16 to stay comparable.
        "--dtype",
        "half",
        "--kv-cache-dtype",
        store.kv,
        "--cpu-offload-gb",
        "0",
        "--offload-group-size",
        "0",
        "--max-model-len",
        str(store.context),
        "--max-num-seqs",
        str(store.slots),
        "--reasoning-parser",
        "qwen3",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "qwen3_coder",
        "--trust-remote-code",
        "--language-model-only",
    ]
    command += V100_ARGS if store.gpu is GPU.V100 else H100_ARGS
    command += ["--override-generation-config", json.dumps({"min_p": store.min_p})]
    if store.mtp is not None:
        speculative = {
            "method": "mtp",
            "num_speculative_tokens": store.mtp,
            "kv_cache_dtype": store.kv,
        }
        if store.gpu is GPU.V100:
            # The drafter's CUDA graphs would take the memory that its full-context KV cache needs.
            speculative["enforce_eager"] = True
        command += ["--speculative-config", json.dumps(speculative)]
    return command


def _build_llama_command(*, store: Store, pool: int | None) -> list[str]:
    command = [
        "llama-server",
        "-hf",
        store.model,
        "--alias",
        MODEL_NAME,
        "--port",
        str(PORT),
        "-ngl",
        "all",
        "-fa",
        "on",
        "-ub",
        "2048",
        "--kv-unified-per-slot",
        str(store.context),
        "-np",
        str(store.slots),
        "-ctk",
        store.kv,
        "-ctv",
        store.kv,
        "--no-mmproj",
        "--temp",
        "1.0",
        "--top-p",
        "0.95",
        "--top-k",
        "20",
        "--min-p",
        str(store.min_p),
    ]
    # Sizes the shared KV cache, which otherwise holds the full context for every slot.
    if pool is not None:
        command += ["-c", str(pool)]
    if store.mtp is not None:
        command += [
            "--spec-type",
            "draft-mtp",
            "--spec-draft-n-max",
            str(store.mtp),
            "-ctkd",
            store.kv,
            "-ctvd",
            store.kv,
        ]
        if store.p_min is not None:
            command += ["--spec-draft-p-min", str(store.p_min)]
    return command
