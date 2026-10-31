import json
import os
import signal
import socket
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple
from urllib.request import urlopen
from uuid import uuid4

from huggingface_hub import hf_hub_download, snapshot_download

from src.shared.utils import log_status, show_table

PORT = 8080


class ServerConfig(NamedTuple):
    quant: str
    context: int
    slots: int
    kv: str
    draft: int | None = None
    p_min: float | None = None
    draft_ubatch: int | None = None
    backend: str = "llama.cpp"
    batched_tokens: int = 8192
    memory_utilization: float = 0.9

    def __str__(self) -> str:
        mtp = {"mtp": self.draft, "p": self.p_min, "dub": self.draft_ubatch} if self.draft else {}
        quant = self.quant.rsplit("/", 1)[-1]
        batch = f"-batch{self.batched_tokens}" if self.backend == "vllm" else ""
        return (
            f"{self.backend}-{quant}-slots{self.slots}-ctx{self.context}-kv{self.kv}{batch}"
            + "".join(f"-{key}{value}" for key, value in mtp.items() if value is not None)
        )


@dataclass(frozen=True)
class ModelFiles:
    model: Path
    mmproj: Path | None = None
    mtp: Path | None = None


def gpu_profile(profiles: dict[str, Any]) -> str:
    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    gpu = subprocess.check_output(query, text=True).splitlines()[0].strip()
    for profile in profiles:
        if profile.lower() in gpu.lower():
            return profile
    raise ValueError(f"No profile matches GPU {gpu!r}")


def download_model(model: str, config: ServerConfig) -> ModelFiles:
    if config.backend == "vllm":
        return ModelFiles(model=Path(snapshot_download(config.quant)))
    if config.backend != "llama.cpp":
        raise ValueError(f"Unknown server backend: {config.backend}")
    name = model.rsplit("/", 1)[-1]
    repo = f"unsloth/{name}-GGUF"
    return ModelFiles(
        model=Path(hf_hub_download(repo, f"{name}-{config.quant}.gguf")),
        mmproj=Path(hf_hub_download(repo, "mmproj-F16.gguf")),
        mtp=Path(hf_hub_download(repo, f"MTP/mtp-{name}-Q4_0.gguf")),
    )


@contextmanager
def serve(
    files: ModelFiles,
    model: str,
    log_path: Path,
    config: ServerConfig,
    timeout: float = 1800,
) -> Iterator[None]:
    command = server_command(files, model, config)
    container = None
    if config.backend == "vllm":
        container = f"dense-to-moe-vllm-{uuid4().hex[:12]}"
        parent = socket.gethostname()
        command = [
            "docker",
            "run",
            "--rm",
            "--pull",
            "always",
            "--name",
            container,
            "--gpus",
            "all",
            "--network",
            f"container:{parent}",
            "--volumes-from",
            parent,
            "--pid",
            f"container:{parent}",
            "--shm-size",
            "16g",
            "--env",
            "VLLM_ENABLE_CUDA_COMPATIBILITY=1",
            "vllm/vllm-openai:latest",
            *command[2:],
        ]
    log_status(f"Starting {config.backend} with {config}")
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
    try:
        _wait_until_ready(process, log_path, timeout)
        _show_config(config)
        os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{PORT}/v1"
        os.environ["OPENAI_API_KEY"] = "sk-local"
        yield
    finally:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=30)
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        if container:
            subprocess.run(
                ["docker", "rm", "--force", container],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                timeout=30,
                check=False,
            )


def server_command(files: ModelFiles, model: str, config: ServerConfig) -> list[str]:
    if config.backend == "vllm":
        options = {
            "--served-model-name": model,
            "--host": "127.0.0.1",
            "--port": PORT,
            "--max-model-len": config.context,
            "--max-num-seqs": config.slots,
            "--max-num-batched-tokens": config.batched_tokens,
            "--gpu-memory-utilization": config.memory_utilization,
            "--kv-cache-dtype": config.kv,
            "--reasoning-parser": "qwen3",
            "--tool-call-parser": "qwen3_coder",
            "--override-generation-config": json.dumps(
                {
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "top_k": 20,
                    "min_p": 0.0,
                    "presence_penalty": 0.0,
                    "repetition_penalty": 1.0,
                }
            ),
            "--speculative-config": (
                json.dumps({"method": "mtp", "num_speculative_tokens": config.draft})
                if config.draft
                else None
            ),
        }
        return [
            "vllm",
            "serve",
            str(files.model),
            "--enable-auto-tool-choice",
            "--enable-prefix-caching",
            "--enable-chunked-prefill",
            *(str(part) for option in options.items() if option[1] is not None for part in option),
        ]
    if config.backend != "llama.cpp":
        raise ValueError(f"Unknown server backend: {config.backend}")
    options = {
        "--model": files.model,
        "--mmproj": files.mmproj,
        "--alias": model,
        "--flash-attn": "on",
        "--n-gpu-layers": "all",
        "--port": PORT,
        "--cache-ram": 32768,
        "--temp": 1.0,
        "--top-p": 0.95,
        "--top-k": 20,
        "--min-p": 0.0,
        "--presence-penalty": 0.0,
        "--repeat-penalty": 1.0,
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
    return [
        "llama-server",
        *(str(part) for option in options.items() if option[1] is not None for part in option),
    ]


def _show_config(config: ServerConfig) -> None:
    context = config.context
    if config.backend == "llama.cpp":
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
        config.backend,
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
    deadline = time.monotonic() + timeout
    while process.poll() is None:
        try:
            urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2).close()
            return
        except OSError:
            if time.monotonic() > deadline:
                message = f"Inference server was not ready after {timeout:.0f} seconds"
                raise TimeoutError(message) from None
            time.sleep(0.5)
    raise RuntimeError(f"Inference server exited with status {process.returncode}, see {log_path}")
