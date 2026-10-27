import json
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

from src.utils import show_table

PORT = 8080
SLOTS = 4
# Only options that differ from the llama-server defaults.
SERVER_OPTIONS = {
    "--port": PORT,
    "--ctx-size": SLOTS * 114688,
    "--parallel": SLOTS,
    "--cache-ram": 16384,
    "--flash-attn": "on",
    "--cache-type-k": "q4_0",
    "--cache-type-v": "q4_0",
    "--spec-type": "draft-mtp",
    "--spec-draft-n-max": 2,
    "--temp": 1.0,
    "--top-k": 20,
    "--min-p": 0.0,
}


@dataclass(frozen=True)
class ModelFiles:
    model: Path
    mmproj: Path
    mtp: Path


def download_model(model: str) -> ModelFiles:
    name = model.rsplit("/", 1)[-1].removesuffix("-GGUF")
    return ModelFiles(
        model=Path(hf_hub_download(model, f"{name}-UD-Q4_K_XL.gguf")),
        mmproj=Path(hf_hub_download(model, "mmproj-F16.gguf")),
        mtp=Path(hf_hub_download(model, f"MTP/mtp-{name}-Q4_0.gguf")),
    )


@contextmanager
def serve(files: ModelFiles, model: str, log_path: Path) -> Iterator[None]:
    options = {
        **SERVER_OPTIONS,
        "--model": files.model,
        "--mmproj": files.mmproj,
        "--spec-draft-model": files.mtp,
        "--alias": model,
    }
    command = [
        "llama-server",
        "--no-reasoning-preserve",
        *(str(part) for option in options.items() for part in option),
    ]
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        _wait_until_ready(process, log_path)
        _show_memory()
        os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{PORT}/v1"
        os.environ["OPENAI_API_KEY"] = "sk-local"
        yield
    finally:
        process.terminate()
        process.wait()


def _show_memory() -> None:
    with urlopen(f"http://127.0.0.1:{PORT}/props") as response:
        context = json.load(response)["default_generation_settings"]["n_ctx"]
    query = ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]
    used, total = (
        int(mib) / 1024
        for mib in subprocess.check_output(query, text=True).splitlines()[0].split(",")
    )
    show_table(
        "llama-server",
        {
            "Context": f"{context:,} tokens",
            "GPU used": f"{used:.1f} / {total:.1f} GiB ({used / total:.0%})",
            "GPU free": f"{total - used:.1f} GiB",
        },
    )


def _wait_until_ready(process: subprocess.Popen, log_path: Path, timeout: float = 600) -> None:
    deadline = time.monotonic() + timeout
    while process.poll() is None:
        try:
            urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).close()
            return
        except OSError:
            if time.monotonic() > deadline:
                message = f"llama-server was not ready after {timeout:.0f} seconds"
                raise TimeoutError(message) from None
            time.sleep(0.5)
    raise RuntimeError(f"llama-server exited with status {process.returncode}, see {log_path}")
