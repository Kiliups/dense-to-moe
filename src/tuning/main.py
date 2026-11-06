import asyncio
import json
import os
import re
import time
from itertools import product
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

from openai import AsyncOpenAI, OpenAIError
from rich.console import Console
from rich.table import Table

from shared.server import BASE_URL, MODEL_NAME, PORT, serve_model
from shared.store import init_store
from shared.utils import Config, load_module_config, load_profile, logger, prepare_run

CLIENT_TIMEOUT = 60 * 60
CHARS_PER_TOKEN = 16
WARMUP_TOKENS = 64
# How PyTorch, vLLM and llama.cpp report that the GPU memory ran out.
OUT_OF_MEMORY_PATTERN = re.compile(
    r"out.?of.?memory|no available memory|available kv cache memory|free memory on device"
    r"|(failed|unable) to allocate",
    re.IGNORECASE,
)


def main() -> None:
    store = prepare_run(config=Config.TUNING)
    tuning = load_module_config(config=Config.TUNING)
    results = []
    for backend, options in tuning["backends"].items():
        for values in product(*options.values()):
            candidate = dict(zip(options, values, strict=True))
            logger.info("%s: %s", backend, _describe(values=candidate))
            _, gpu, profile = load_profile(backend=backend)
            config = profile | candidate
            run_dir = store.run_dir / "_".join(map(str, [backend, *values]))
            run_dir.mkdir()
            run = init_store(
                run_dir=run_dir,
                gpu=gpu,
                backend=backend,
                config=config | {"mtp": config.get("mtp") or None},
            )
            result = {"backend": backend, **candidate, "status": "ok", "tps": 0}

            try:
                with serve_model():
                    measured = asyncio.run(_measure(slots=run.slots, tuning=tuning))
            # A configuration that does not fit on the GPU is a result, not a reason to stop.
            except (RuntimeError, OSError, OpenAIError) as error:
                log_path = run_dir / "server.log"
                if reason := _find_out_of_memory(log_path=log_path):
                    result |= {"status": "out of memory", "error": reason}
                    logger.warning("out of memory: %s", reason)
                else:
                    result |= {"status": "failed", "error": str(error)}
                    logger.error("failed: %s, see %s", type(error).__name__, log_path)
            else:
                result |= measured
                logger.info("%s", _describe(values=measured))

            results.append(result)
            results.sort(key=lambda result: -result["tps"])
            (store.run_dir / "results.json").write_text(json.dumps(results, indent=2))
    _print_results(results=results)


def _find_out_of_memory(*, log_path: Path) -> str | None:
    if not log_path.exists():
        return None
    lines = log_path.read_text(errors="replace").splitlines()
    return next((line.strip() for line in lines if OUT_OF_MEMORY_PATTERN.search(line)), None)


def _describe(*, values: dict[str, Any]) -> str:
    return " ".join(f"{name}={value}" for name, value in values.items())


def _print_results(*, results: list[dict[str, Any]]) -> None:
    columns = [name for name in results[0] if name != "error"]
    table = Table(*columns, title="Results, best first")
    for result in results:
        table.add_row(*(str(result.get(column, "")) for column in columns))
    Console().print(table)


async def _measure(*, slots: int, tuning: dict[str, int]) -> dict[str, float]:
    # Speculation depends on how predictable the text is, so the prompt must be realistic.
    sources = sorted(Path(os.__file__).parent.glob("*.py"))
    text = "".join(source.read_text() for source in sources)
    tokens = _tokenize(text=text[: tuning["filled_context"] * CHARS_PER_TOKEN])
    size = tuning["filled_context"] - tuning["generated_tokens"]
    # Shifted by a token, so that no request reuses another's prefix cache.
    prompts = [tokens[offset : offset + size] for offset in range(2 * slots)]
    async with AsyncOpenAI(
        base_url=BASE_URL, api_key="local", timeout=CLIENT_TIMEOUT, max_retries=0
    ) as client:
        # One-time costs like kernel compilation must not count towards the measurement.
        await _generate_all(client=client, prompts=prompts[slots:], max_tokens=WARMUP_TOKENS)
        start = time.perf_counter()
        runs = await _generate_all(
            client=client, prompts=prompts[:slots], max_tokens=tuning["generated_tokens"]
        )
    elapsed = time.perf_counter() - start
    return {
        "tps": round(sum(generated for generated, _, _ in runs) / elapsed, 2),
        "encode_tps": round(slots * size / max(encode for _, encode, _ in runs), 2),
        "decode_tps": round(sum(generated / decode for generated, _, decode in runs), 2),
    }


async def _generate_all(
    *, client: AsyncOpenAI, prompts: list[list[int]], max_tokens: int
) -> list[tuple[int, float, float]]:
    return await asyncio.gather(
        *(_generate(client=client, prompt=prompt, max_tokens=max_tokens) for prompt in prompts)
    )


async def _generate(
    *, client: AsyncOpenAI, prompt: list[int], max_tokens: int
) -> tuple[int, float, float]:
    start = time.perf_counter()
    first_token = 0.0
    generated = 0
    stream = await client.completions.create(
        model=MODEL_NAME,
        prompt=prompt,
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"ignore_eos": True},
    )
    async for chunk in stream:
        first_token = first_token or time.perf_counter()
        generated = chunk.usage.completion_tokens if chunk.usage else generated
    return generated, first_token - start, time.perf_counter() - first_token


def _tokenize(*, text: str) -> list[int]:
    # vLLM reads `prompt` and llama-server reads `content`.
    body = json.dumps({"model": MODEL_NAME, "prompt": text, "content": text}).encode()
    headers = {"Content-Type": "application/json"}
    request = Request(f"http://localhost:{PORT}/tokenize", data=body, headers=headers)
    with urlopen(request) as response:  # noqa: S310
        return json.load(response)["tokens"]


if __name__ == "__main__":
    main()
