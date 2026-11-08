# Replays the calibration runs and stores, per sample, teacher logits and FFN neurons of tokens.

import copy
import json
import re
import time
import zlib
from collections import Counter
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from compressed_tensors.compressors import PackedQuantizationCompressor
from compressed_tensors.utils import get_direct_state_dict
from huggingface_hub import snapshot_download
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalLogInfo, EvalSample, list_eval_logs, read_eval_log_samples
from safetensors import safe_open
from transformers import (
    AutoConfig,
    AutoModelForImageTextToText,
    AutoTokenizer,
    DynamicCache,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from shared.utils import logger

# Random samples are replayed up to about REPLAY_TOKENS, all with teacher logits, and random
# tokens among them keep their FFN neurons.
REPLAY_TOKENS, NEURON_TOKENS = 10_000_000, 50_000
TOP_LOGPROBS = 32
# Kept neurons are the fewest whose squared contribution reaches a coverage of the layer total.
COVERAGES = (0.8, 0.9, 0.95)
# Bounds the peak memory of the contribution sort and the full-vocabulary logits.
CHUNK_TOKENS = 1024
E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
KV_DTYPES = {"fp8": E4M3, "fp8_e4m3": E4M3, "fp8_e5m2": E5M2}  # vLLM's FP8 --kv-cache-dtype
# The MTP drafter has its own layers, whose scales must not replace the model's.
KV_SCALE = re.compile(r"(?<!mtp\.)layers\.(\d+)\.self_attn\.([kv])_scale$")


def _unpack_weight(*, module: torch.nn.Module) -> torch.Tensor:
    state = get_direct_state_dict(module)
    return PackedQuantizationCompressor.decompress(state, module.quantization_scheme)["weight"]


class Recorder:
    def __init__(self, *, llm: PreTrainedModel) -> None:
        self.llm = llm
        modules = [m for name, m in llm.named_modules() if name.endswith("mlp.down_proj")]
        # A neuron's contribution is its activation times the norm of its down_proj column.
        self.norms = [_unpack_weight(module=m).norm(dim=0, dtype=torch.float32) for m in modules]
        # Per layer, on the GPU: tokens, |activation| of all and kept neurons, kept per coverage.
        self.stats = torch.zeros(len(modules), 3 + len(COVERAGES), device="cuda")
        self.keep = torch.zeros(0, dtype=torch.bool)  # Tokens of the running chunk to record.
        # Per layer, the chunks recorded during the running replay.
        self._indices: list[list[np.ndarray]] = []
        self._counts: list[list[np.ndarray]] = []
        for layer, module in enumerate(modules):
            module.register_forward_pre_hook(partial(self._record, layer))

    # PyTorch calls hooks with positional arguments.
    def _record(self, layer: int, _module: torch.nn.Module, args: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        activation = args[0][0][self.keep].float()
        power = (activation * self.norms[layer]).square()
        total = power.sum(dim=1, keepdim=True)
        if not total.isfinite().all():
            raise FloatingPointError(f"layer {layer} activations are not finite")
        sorted_power, order = power.sort(dim=1, descending=True)
        cumulative = sorted_power.cumsum(dim=1)
        counts = torch.stack([(cumulative < c * total).sum(dim=1) + 1 for c in COVERAGES])
        kept = torch.arange(power.shape[1], device=power.device) < counts[-1].unsqueeze(1)
        # Moved to the CPU per chunk, since a whole sample does not fit on the GPU.
        self._indices[layer].append(order[kept].cpu().numpy().astype(np.uint16))
        self._counts[layer].append(counts.cpu().numpy().astype(np.uint16))
        abs_sums = [activation.abs().sum(), activation.gather(1, order)[kept].abs().sum()]
        self.stats[layer, :3] += torch.stack([total.new_tensor(len(total)), *abs_sums])
        self.stats[layer, 3:] += counts.sum(dim=1)

    def replay(
        self,
        *,
        tokens: list[int],
        cache: DynamicCache | None,
        mask: np.ndarray,
        chunk: int,
    ) -> dict[str, np.ndarray]:
        """Run the tokens chunk by chunk and keep all top log-probs and masked tokens' neurons."""
        torch.cuda.empty_cache()
        self._indices, self._counts = [[] for _ in self.norms], [[] for _ in self.norms]
        values, indices = [], []
        with torch.inference_mode():
            for start in range(0, len(tokens), chunk):
                part = slice(start, start + chunk)
                self.keep = torch.from_numpy(mask[part]).cuda()
                ids = torch.tensor([tokens[part]], device="cuda")
                output = self.llm(input_ids=ids, past_key_values=cache, use_cache=True)
                cache = output.past_key_values
                top = output.logits[0].float().log_softmax(dim=-1).topk(TOP_LOGPROBS)
                values.append(top.values.half().cpu().numpy())
                indices.append(top.indices.cpu().numpy().astype(np.uint32))
        layers = [np.concatenate(chunks) for chunks in self._indices]
        return {
            "logprob_values": np.concatenate(values),
            "logprob_indices": np.concatenate(indices),
            # Kept neurons of each active token, most contributing first, so lower coverages are
            # prefixes. Layer l's entries are active_indices[offsets[l]:offsets[l + 1]].
            "active_indices": np.concatenate(layers),
            "active_layer_offsets": np.cumsum([0, *map(len, layers)], dtype=np.int64),
            # [coverages, layers, active tokens] kept neurons per token; stored ones use the last.
            "active_counts": np.stack([np.concatenate(c, axis=1) for c in self._counts], axis=1),
        }

    def check_chunking(self, *, new_cache: Callable[[], Any]) -> None:
        # Hybrid models may drop their linear-attention state between chunks, corrupting replays.
        tokens, size = list(range(1000, 1000 + CHUNK_TOKENS)), CHUNK_TOKENS // 4
        mask = np.zeros(CHUNK_TOKENS, dtype=bool)
        whole, chunked = (
            self.replay(tokens=tokens, cache=new_cache(), mask=mask, chunk=c)["logprob_values"]
            for c in (CHUNK_TOKENS, size)
        )
        error = np.abs(whole[size:, 0].astype(np.float32) - chunked[size:, 0]).mean()
        if error > 0.05:  # noqa: PLR2004
            raise RuntimeError(f"chunked replay diverges from one forward by {error:.3f} nats")

    def log_summary(self) -> None:
        tokens, all_abs, kept_abs, *kept = self.stats.T.cpu()
        if not tokens.sum():  # Resumed or failed samples leave nothing to summarize.
            return
        width = len(self.norms[0])
        # Mean over layers of the kept neurons per token, for each coverage.
        means = [round((layer_kept / tokens).mean().item()) for layer_kept in kept]
        logger.info("kept neurons per token at coverages %s: %s of %d", COVERAGES, means, width)
        neurons, stored = tokens.sum() * width, kept[-1].sum()
        dropped = (all_abs.sum() - kept_abs.sum()) / (neurons - stored)
        message = "mean |activation|: all %.4f, kept %.4f, dropped %.4f"
        logger.info(message, all_abs.sum() / neurons, kept_abs.sum() / stored, dropped)


def _load_model(*, model: str) -> PreTrainedModel:
    config = AutoConfig.from_pretrained(model)
    # compressed-tensors can't size FP8 KV for a multimodal config, so the replay does it itself.
    config.quantization_config["kv_cache_scheme"] = None
    # The quantization config names multimodal module paths, which AutoModelForCausalLM lacks.
    llm = AutoModelForImageTextToText.from_pretrained(
        model, config=config, dtype=torch.half, attn_implementation="sdpa"
    ).to("cuda")
    # The fully unpacked model outgrows the V100, so each layer is unpacked only while it runs.
    llm.ct_decompress_hook.remove()
    for module in llm.modules():
        if hasattr(module, "weight_packed"):
            module.register_forward_pre_hook(
                lambda m, _: setattr(m, "weight", _unpack_weight(module=m))
            )
            module.register_forward_hook(lambda m, *_: delattr(m, "weight"))
    return llm


def _kv_cache_factory(*, model: str, llm: PreTrainedModel, kv: str) -> Callable[[], Any]:
    """Return a factory of caches that hold K and V as they come back from vLLM's FP8 KV cache."""
    if (dtype := KV_DTYPES.get(kv)) is None:
        return lambda: None
    # vLLM reads static per-head KV scales from the checkpoint and keeps them in FP32.
    scales = {}
    root = Path(snapshot_download(model, allow_patterns="*.safetensors"))
    for path in root.glob("*.safetensors"):
        with safe_open(path, framework="pt", device="cuda") as file:
            for key in file.keys():  # noqa: SIM118
                if match := KV_SCALE.search(key):
                    # Broadcast over [batch, heads, tokens, head_dim].
                    scales[int(match[1]), match[2]] = file.get_tensor(key).float().view(-1, 1, 1)
    limit = torch.finfo(dtype).max

    def new_cache() -> DynamicCache:
        cache = DynamicCache(config=llm.config)
        update = cache.update

        def quantized_update(*args: Any) -> Any:  # noqa: ANN401
            key, value, layer, *rest = args  # Transformers passes these positionally.
            # vLLM uses 1.0 without checkpoint scales and saturates instead of overflowing to NaN.
            k, v = scales.get((layer, "k"), 1.0), scales.get((layer, "v"), 1.0)
            key = ((key.float() / k).clamp(-limit, limit).to(dtype).float() * k).to(key)
            value = ((value.float() / v).clamp(-limit, limit).to(dtype).float() * v).to(value)
            return update(key, value, layer, *rest)

        cache.update = quantized_update
        return cache

    return new_cache


def _final_event(*, sample: EvalSample) -> ModelEvent | None:
    # The last agent call that ended normally holds the longest context the server saw.
    for event in reversed(sample.events):
        if isinstance(event, ModelEvent) and event.origin in {None, "agent"} and not event.error:
            output = event.output
            if output.choices and output.usage and output.stop_reason != "model_length":
                return event
    return None


def _tokenize(*, tokenizer: PreTrainedTokenizerBase, event: ModelEvent) -> tuple[list[int], int]:
    if event.call is None or event.call.response is None:
        raise ValueError("the log has no raw model call; run calibration with log_model_api=True")
    # Exactly what the server received and returned, so the replay matches its tokens.
    request, response = cast("dict[str, Any]", event.call.request), event.call.response
    # Copied, since the log may share one dict between identical messages.
    messages = copy.deepcopy([*request["messages"], cast("Any", response)["choices"][0]["message"]])
    for message in messages:
        # vLLM parses tool arguments before templating; the template reads reasoning_content.
        for call in message.get("tool_calls") or []:
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        if "reasoning" in message:
            message["reasoning_content"] = message.pop("reasoning")
    tools, usage = request.get("tools"), event.output.usage
    template = partial(tokenizer.apply_chat_template, tools=tools, tokenize=True, return_dict=False)
    tokens, prompt = template(messages), template(messages[:-1], add_generation_prompt=True)
    # Inspect subtracts cached tokens from the input tokens.
    if usage is None or len(prompt) != usage.input_tokens + (usage.input_tokens_cache_read or 0):
        raise ValueError(f"replay prompt has {len(prompt)} tokens, server had {usage}")
    # Generated text can re-tokenize differently, which is close enough to keep.
    if len(tokens) != usage.total_tokens:
        logger.warning("replay has %d tokens, server had %d", len(tokens), usage.total_tokens)
    return tokens, len(prompt)


def _save(*, path: Path, arrays: dict[str, Any]) -> int:
    # One uncompressed file in one go, renamed after so a crash leaves no half capture.
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        np.savez(file, allow_pickle=False, **arrays)
        size = file.tell()
    temporary.replace(path)
    return size


def _usable(*, run_dir: Path, full: bool) -> Iterator[tuple[EvalLogInfo, str, ModelEvent]]:
    # "full" also restores the raw model calls, which only the tokenization needs.
    read = partial(read_eval_log_samples, all_samples_required=False)
    for info in list_eval_logs(str(run_dir)):
        for sample in read(info, resolve_attachments="full" if full else False):
            if sample.error is None and (event := _final_event(sample=sample)):
                key = sample.uuid or f"{Path(info.name).stem}-{sample.id}-{sample.epoch}"
                yield info, key, event


def capture_run(*, model: str, kv: str, context: int, run_dir: Path, out_dir: Path) -> int:
    """Capture a seeded random subset of the successful samples and return how many exist."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model)
    recorder = Recorder(llm=(llm := _load_model(model=model)))
    new_cache = _kv_cache_factory(model=model, llm=llm, kv=kv)
    recorder.check_chunking(new_cache=new_cache)
    # Reads are fast, so a first pass over the logs turns the budgets into keep rates.
    total = sum(
        cast("Any", e.output.usage).total_tokens for *_, e in _usable(run_dir=run_dir, full=False)
    )
    sample_rate = min(1, REPLAY_TOKENS / max(total, 1))
    neuron_rate = min(1, NEURON_TOKENS / max(min(total, REPLAY_TOKENS), 1))
    logger.info(
        "keep rates of samples %g and neurons %g of %d tokens", sample_rate, neuron_rate, total
    )
    captured, stored, tokens_per_task = 0, 0, Counter[str]()
    # Progress counts towards the expected replayed tokens; the ETA uses this run's speed only.
    expected, replayed, started = min(total, REPLAY_TOKENS), 0, time.monotonic()
    # Writes to the share take minutes, so one thread saves while the next sample replays.
    with ThreadPoolExecutor(max_workers=1) as writer:
        pending: Future[int] = writer.submit(lambda: 0)
        for info, key, event in _usable(run_dir=run_dir, full=True):
            # Seeded by the sample, so a resumed run picks the same samples and tokens.
            rng = np.random.default_rng(zlib.crc32(key.encode()))
            if rng.random() >= sample_rate:
                continue
            path = out_dir / f"{key}.npz"
            # Captures of an interrupted run are kept and only count towards the totals.
            if path.exists():
                with np.load(path) as capture:
                    tokens_per_task[info.task] += len(capture["token_ids"])
                captured, stored = captured + 1, stored + path.stat().st_size
                continue
            try:
                tokens, prompt_tokens = _tokenize(tokenizer=tokenizer, event=event)
                # The server never held more than its context, so a longer replay is wrong.
                if len(tokens) > context:
                    raise ValueError(f"{len(tokens)} tokens exceed the context {context}")  # noqa: TRY301
                mask = rng.random(len(tokens)) < neuron_rate
                arrays = recorder.replay(
                    tokens=tokens, cache=new_cache(), mask=mask, chunk=CHUNK_TOKENS
                )
            except Exception:  # noqa: BLE001
                logger.exception("sample %s: replay failed", key)
                continue
            # Waiting for the previous write keeps one finished sample in RAM and raises its error.
            stored += pending.result()
            source = {"log": info.name, "task": info.task, "sample": key}
            arrays["active_tokens"] = np.flatnonzero(mask).astype(np.int32)
            arrays["token_ids"] = np.array(tokens, dtype=np.int32)
            arrays["prompt_tokens"] = np.array(prompt_tokens)
            arrays["source"] = np.array(json.dumps(source))
            pending = writer.submit(_save, path=path, arrays=arrays)
            captured += 1
            tokens_per_task[info.task] += len(tokens)
            replayed += len(tokens)
            done = tokens_per_task.total()
            eta = max(expected - done, 0) * (time.monotonic() - started) / replayed / 3600
            message = "captured %s: %d tokens, %d/%d (%.1f%%), about %.1f h left"
            logger.info(message, path, len(tokens), done, expected, 100 * done / expected, eta)
        stored += pending.result()
    recorder.log_summary()
    logger.info("tokens: %s, total %d", dict(tokens_per_task), tokens_per_task.total())
    logger.info("captures: %.2f GB", stored / 1e9)
    return captured
