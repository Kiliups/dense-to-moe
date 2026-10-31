import json
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

from src.utils import log_status, show_table

PORT = 8080


class ServerConfig(NamedTuple):
    quant: str
    context: int
    slots: int
    kv: str
    draft: int | None = None
    p_min: float | None = None
    draft_ubatch: int | None = None

    def __str__(self) -> str:
        mtp = {"mtp": self.draft, "p": self.p_min, "dub": self.draft_ubatch} if self.draft else {}
        return f"{self.quant}-slots{self.slots}-ctx{self.context}-kv{self.kv}" + "".join(
            f"-{key}{value}" for key, value in mtp.items() if value is not None
        )


@dataclass(frozen=True)
class ModelFiles:
    model: Path
    mmproj: Path
    mtp: Path


def gpu_profile(profiles: dict[str, Any]) -> str:
    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    gpu = subprocess.check_output(query, text=True).splitlines()[0].strip()
    for profile in profiles:
        if profile.lower() in gpu.lower():
            return profile
    raise ValueError(f"No profile matches GPU {gpu!r}")


def download_model(model: str, quant: str) -> ModelFiles:
    name = model.rsplit("/", 1)[-1]
    repo = f"unsloth/{name}-GGUF"
    log_status(f"Resolving model files from {repo}")
    files = ModelFiles(
        model=_download(repo, f"{name}-{quant}.gguf"),
        mmproj=_download(repo, "mmproj-F16.gguf"),
        mtp=_download(repo, f"MTP/mtp-{name}-Q4_0.gguf"),
    )
    log_status("Model files ready")
    return files


def _download(repo: str, filename: str) -> Path:
    log_status(f"Downloading {repo}/{filename}")
    path = Path(hf_hub_download(repo, filename))
    log_status(f"Ready {path}")
    return path


@contextmanager
def serve(
    files: ModelFiles,
    model: str,
    log_path: Path,
    config: ServerConfig,
    timeout: float = 1800,
) -> Iterator[None]:
    options = {
        "--model": files.model,
        "--mmproj": files.mmproj,
        "--alias": model,
        "--flash-attn": "on",
        "--n-gpu-layers": "all",
        "--port": PORT,
        "--cache-ram": 32768,
        "--temp": 1.0,
        "--top-k": 20,
        "--min-p": 0.0,
        "--parallel": config.slots,
        "--ctx-size": config.slots * config.context,
        "--cache-type-k": config.kv,
        "--cache-type-v": config.kv,
        "--spec-draft-type-k": config.kv,
        "--spec-draft-type-v": config.kv,
        "--spec-type": "draft-mtp" if config.draft else "none",
        "--spec-draft-model": files.mtp if config.draft else None,
        "--spec-draft-n-max": config.draft or None,
        "--spec-draft-n-ubatch": config.draft_ubatch if config.draft else None,
        "--spec-draft-p-min": config.p_min if config.draft else None,
    }
    command = [
        "llama-server",
        "--no-reasoning-preserve",
        *(str(part) for option in options.items() if option[1] is not None for part in option),
    ]
    log_status(f"Starting llama-server with {config}")
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        log_status(f"Waiting for llama-server (log: {log_path})")
        _wait_until_ready(process, log_path, timeout)
        _show_config(config)
        os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{PORT}/v1"
        os.environ["OPENAI_API_KEY"] = "sk-local"
        yield
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def _show_config(config: ServerConfig) -> None:
    with urlopen(f"http://127.0.0.1:{PORT}/props") as response:
        context = json.load(response)["default_generation_settings"]["n_ctx"]
    query = ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]
    used, total = (
        int(mib) / 1024
        for mib in subprocess.check_output(query, text=True).splitlines()[0].split(",")
    )
    mtp = (
        {
            "MTP draft": config.draft,
            "MTP p_min": config.p_min,
            "MTP microbatch": config.draft_ubatch,
        }
        if config.draft
        else {}
    )

    show_table(
        "llama-server",
        {
            "Quant": config.quant,
            "Slots": config.slots,
            "Context": f"{context:,} tokens",
            "KV cache": config.kv,
            **{key: value for key, value in mtp.items() if value is not None},
            "GPU used": f"{used:.1f} / {total:.1f} GiB ({used / total:.0%})",
            "GPU free": f"{total - used:.1f} GiB",
        },
    )


def _wait_until_ready(process: subprocess.Popen, log_path: Path, timeout: float = 1800) -> None:
    started = time.monotonic()
    deadline = started + timeout
    last_report = started
    while process.poll() is None:
        try:
            urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).close()
            log_status(f"llama-server ready after {time.monotonic() - started:.1f}s")
            return
        except OSError:
            now = time.monotonic()
            if now > deadline:
                message = f"llama-server was not ready after {timeout:.0f} seconds"
                raise TimeoutError(message) from None
            if now - last_report >= 10:
                log_status(f"Still waiting for llama-server after {now - started:.0f}s")
                last_report = now
            time.sleep(0.5)
    raise RuntimeError(f"llama-server exited with status {process.returncode}, see {log_path}")
