import os
import time
import uuid
from collections.abc import Generator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from transformers import PreTrainedModel
from transformers.cli.serve import Serve
from transformers.cli.serving.utils import Modality, split_model_id

from src.ui import console


@contextmanager
def serve(
    model: str, port: int = 8080, load_in_4bit: bool = True
) -> Generator[PreTrainedModel]:
    server = Serve(
        force_model=model,
        device="cuda",
        dtype="float16",
        quantization="bnb-4bit" if load_in_4bit else None,
        host="127.0.0.1",
        port=port,
        chat_template_kwargs='{"reasoning_effort": "xhigh"}',
        non_blocking=True,
    )
    try:
        while not server.server.started:
            if not server._thread.is_alive():
                raise RuntimeError("server failed to start")
            time.sleep(0.1)

        manager = server._model_manager
        repo, gguf_file = split_model_id(model)
        llm, processor = manager.load_model_and_processor(
            manager.process_model_name(repo), gguf_file=gguf_file
        )
        if manager.get_model_modality(llm, processor=processor) is Modality.LLM:
            raise ValueError("The full benchmark suite requires a vision-capable model")
        os.environ["OPENAI_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
        os.environ["OPENAI_API_KEY"] = "sk-local"
        yield llm
    finally:
        server.kill_server()


@dataclass
class _Capture:
    buffer: torch.Tensor
    seen: int = 0
    kept: int = 0


def _report_write_error(future: Future) -> None:
    error = future.exception()
    if error is not None:
        console.print(f"[bold red]✗[/] activation write failed: {error}")


def log_activations(
    llm: PreTrainedModel,
    out_dir: str,
    token_stride: int = 10,
    max_captured_tokens: int = 512,
) -> None:
    """Asynchronously save bit-packed down_proj masks (x > 0) per generation."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    writer = ThreadPoolExecutor(max_workers=1)
    captures: dict[str, _Capture] = {}

    def record(capture: _Capture):
        def hook(module, args):
            x = args[0].flatten(0, -2)
            start = (-capture.seen) % token_stride
            capture.seen += x.shape[0]
            rows = x[start::token_stride][: max_captured_tokens - capture.kept]
            end = capture.kept + rows.shape[0]
            capture.buffer[capture.kept : end] = rows > 0
            capture.kept = end

        return hook

    for name, module in llm.named_modules():
        if name.endswith("mlp.down_proj"):
            proj = cast(torch.nn.Linear, module)
            capture = _Capture(
                torch.empty(
                    (max_captured_tokens, proj.in_features),
                    dtype=torch.bool,
                    device=proj.weight.device,
                )
            )
            captures[name] = capture
            module.register_forward_pre_hook(record(capture))

    generate = cast(Any, llm.generate)

    def logged_generate(*args, **kwargs):
        for capture in captures.values():
            capture.seen = capture.kept = 0
        output = generate(*args, **kwargs)
        masks = {
            name: np.packbits(capture.buffer[: capture.kept].cpu().numpy(), axis=-1)
            for name, capture in captures.items()
        }
        token_ids = output[0, :-1:token_stride][:max_captured_tokens].cpu().numpy()
        writer.submit(
            np.savez,
            out / f"{uuid.uuid4().hex}.npz",
            token_ids=token_ids,
            token_stride=token_stride,
            **masks,  # pyright: ignore[reportArgumentType]
        ).add_done_callback(_report_write_error)
        return output

    llm.generate = logged_generate  # pyright: ignore[reportArgumentType]
