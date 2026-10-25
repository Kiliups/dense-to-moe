import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

PORT = 8080
# Only options that differ from the llama-server defaults.
SERVER_OPTIONS = {
    "--port": PORT,
    "--ctx-size": 32768,
    "--parallel": 1,
    "--flash-attn": "on",
    "--cache-type-k": "q8_0",
    "--cache-type-v": "q8_0",
    "--spec-type": "draft-mtp",
    "--spec-draft-n-max": 2,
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
def serve(files: ModelFiles, model: str) -> Iterator[None]:
    options = {
        **SERVER_OPTIONS,
        "--model": files.model,
        "--mmproj": files.mmproj,
        "--spec-draft-model": files.mtp,
        "--alias": model,
    }
    command = ["llama-server", *(str(part) for option in options.items() for part in option)]
    process = subprocess.Popen(command)
    try:
        _wait_until_ready(process)
        os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{PORT}/v1"
        os.environ["OPENAI_API_KEY"] = "sk-local"
        yield
    finally:
        process.terminate()
        process.wait()


def _wait_until_ready(process: subprocess.Popen, timeout: float = 600) -> None:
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
    raise RuntimeError(f"llama-server exited with status {process.returncode}")
