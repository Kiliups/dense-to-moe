import os
import time
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import torch
from transformers import PreTrainedModel
from transformers.cli.serve import Serve
from transformers.cli.serving.utils import Modality, split_model_id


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


def log_activations(llm: PreTrainedModel, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    acts: dict[str, list[torch.Tensor]] = {}

    def record(name: str):
        def hook(module, args):
            tensor = args[0][0]
            buffer = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
            buffer.copy_(tensor, non_blocking=True)
            acts.setdefault(name, []).append(buffer)

        return hook

    for name, module in llm.named_modules():
        if name.endswith("mlp.down_proj"):
            module.register_forward_pre_hook(record(name))

    generate = cast(Any, llm.generate)

    def logged_generate(*args, **kwargs):
        acts.clear()
        output = generate(*args, **kwargs)
        torch.cuda.synchronize()
        torch.save(
            {
                "token_ids": output[0, :-1].cpu(),
                "activations": {k: torch.cat(v) for k, v in acts.items()},
            },
            out / f"{uuid.uuid4().hex}.pt",
        )
        return output

    llm.generate = logged_generate  # pyright: ignore[reportArgumentType]
