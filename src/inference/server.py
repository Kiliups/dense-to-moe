import json
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen

from huggingface_hub import hf_hub_download

from src.utils import show_table

PORT = 8080


class ServerConfig(NamedTuple):
    quant: str
    context: int
    slots: int
    kv: str
    draft: int
    p_min: float
    draft_ubatch: int = 0
    cache_prompt: bool = True
    cache_ram: int = 32768

    def __str__(self) -> str:
        return (
            f"{self.quant}-slots{self.slots}-ctx{self.context}-kv{self.kv}"
            f"-mtp{self.draft}-p{self.p_min}-dub{self.draft_ubatch}"
            f"-cache{int(self.cache_prompt)}-ram{self.cache_ram}"
        )


@dataclass(frozen=True)
class ModelFiles:
    model: Path
    mmproj: Path
    mtp: Path


def download_model(model: str, quant: str) -> ModelFiles:
    name = model.rsplit("/", 1)[-1].removesuffix("-GGUF")
    return ModelFiles(
        model=Path(hf_hub_download(model, f"{name}-{quant}.gguf")),
        mmproj=Path(hf_hub_download(model, "mmproj-F16.gguf")),
        mtp=Path(hf_hub_download(model, f"MTP/mtp-{name}-Q4_0.gguf")),
    )


@contextmanager
def serve(
    files: ModelFiles,
    model: str,
    log_path: Path,
    config: ServerConfig,
    timeout: float = 600,
) -> Iterator[None]:
    options = {
        "--model": files.model,
        "--mmproj": files.mmproj,
        "--alias": model,
        "--flash-attn": "on",
        "--fit": "off",
        "--n-gpu-layers": "all",
        "--port": PORT,
        "--cache-ram": config.cache_ram,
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
        "--spec-draft-p-min": config.p_min if config.draft else None,
        "--spec-draft-n-ubatch": config.draft_ubatch if config.draft else None,
    }
    command = [
        "llama-server",
        "--no-reasoning-preserve",
        "--cache-prompt" if config.cache_prompt else "--no-cache-prompt",
        *(str(part) for option in options.items() if option[1] is not None for part in option),
    ]
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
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

    show_table(
        "llama-server",
        {
            "Quant": config.quant,
            "Slots": config.slots,
            "Context": f"{context:,} tokens",
            "KV cache": config.kv,
            "MTP draft": f"{config.draft} (p_min={config.p_min})" if config.draft else "off",
            "Draft microbatch": config.draft_ubatch or "inherit",
            "Prompt cache": config.cache_prompt,
            "Host cache": f"{config.cache_ram} MiB",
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
