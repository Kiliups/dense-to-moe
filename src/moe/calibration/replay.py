import copy
import json
import random
import zipfile
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from inspect_ai.event import ModelEvent
from inspect_ai.log import (
    EvalSample,
    list_eval_logs,
    read_eval_log_sample_summaries,
    read_eval_log_samples,
)
from rich import box
from rich.console import Console
from rich.table import Table
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer, DynamicCache

# Top log-probs per token, since the full vocabulary is too big to store.
TOP_LOGPROBS = 32
# Tokens per forward and lm_head call, since a long sample's activations and full-vocabulary
# logits don't fit at once.
LOGITS_CHUNK = 4096
# One layer's active neurons for one chosen token.
LAYER_TYPE = pa.struct(
    [
        ("covered", pa.float16()),
        ("active_count", pa.uint16()),
        ("neuron_ids", pa.list_(pa.uint16())),
    ]
)


@dataclass(frozen=True)
class ActiveNeurons:
    # One layer's active neurons for all chosen tokens, kept on the GPU until the sample is done.
    covered: torch.Tensor  # [chosen tokens]
    active_count: torch.Tensor  # [chosen tokens]
    neuron_ids: torch.Tensor  # every token's ids, flattened in token order


@dataclass(frozen=True)
class ReplayResult:
    neurons_path: Path
    # Per layer, the uids of the shared expert's neurons.
    shared_neuron_ids: list[list[int]]
    neurons_per_layer: int
    # One row each of gate_proj and up_proj and one column of down_proj.
    params_per_neuron: int
    # The params every token runs outside the FFNs, without the vision tower that only images run.
    non_ffn_params: int


def layer_column(*, layer: int) -> str:
    return f"layer_{layer}"


def load_model(*, model: str) -> Any:  # noqa: ANN401
    config = AutoConfig.from_pretrained(model)
    # compressed-tensors can't size FP8 KV for a multimodal config, and the replay needs none.
    config.quantization_config["kv_cache_scheme"] = None
    llm = AutoModelForImageTextToText.from_pretrained(model, config=config, dtype=torch.half)
    llm = llm.to("cuda")
    # compressed-tensors unpacks the INT4 weights on the whole model's first forward,
    # which the replay skips by calling llm.model, so one token triggers it here.
    with torch.inference_mode():
        llm(input_ids=torch.tensor([[0]], device="cuda"), logits_to_keep=1)
    return llm


def final_event(*, sample: EvalSample) -> ModelEvent:
    # The last agent call holds the sample's whole conversation.
    return [
        event
        for event in sample.events
        if isinstance(event, ModelEvent) and event.origin in {None, "agent"} and not event.error
    ][-1]


def tokenize(*, tokenizer: Any, event: ModelEvent) -> tuple[list[int], int]:  # noqa: ANN401
    # The raw request and response, so the tokens match what the server saw.
    request, response = event.call.request, event.call.response
    # Copied, since the log may share one dict between identical messages.
    messages = copy.deepcopy([*request["messages"], response["choices"][0]["message"]])
    for message in messages:
        # The chat template expects parsed tool arguments and reads reasoning_content.
        for call in message.get("tool_calls") or []:
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        if "reasoning" in message:
            message["reasoning_content"] = message.pop("reasoning")
    template = partial(
        tokenizer.apply_chat_template, tools=request.get("tools"), tokenize=True, return_dict=False
    )
    prompt = template(messages[:-1], add_generation_prompt=True)
    return template(messages), len(prompt)


def tokens_per_sample(*, log_dir: Path, activation_tokens: int) -> int:
    samples = sum(
        not sample.error
        for info in list_eval_logs(str(log_dir))
        for sample in read_eval_log_sample_summaries(info)
    )
    return activation_tokens // samples


def choose_positions(*, seed: str | None, answer: range, count: int) -> list[int]:
    # Random answer tokens, seeded by the sample so a rerun picks the same ones.
    rng = random.Random(seed)  # noqa: S311
    return sorted(rng.sample(answer, min(count, len(answer))))


@contextmanager
def register_active_neuron_hooks(
    *,
    llm: Any,  # noqa: ANN401
    positions: list[int],
    contribution_threshold: float,
) -> Iterator[dict[int, ActiveNeurons]]:
    # Hooks for one chunk's forward, so each knows its positions and nothing outlives the block.
    # Yields per layer its ActiveNeurons, filled by the forward in layer order.
    down_projs = [m for name, m in llm.named_modules() if name.endswith("mlp.down_proj")]
    layers: dict[int, ActiveNeurons] = {}

    # PyTorch calls hooks with positional arguments.
    def hook(down_proj: torch.nn.Module, args: tuple[torch.Tensor], layer: int) -> None:  # noqa: PLR0917
        # Only the chosen tokens, since the hook sees the whole sequence.
        activations = args[0][0][positions].float()  # [chosen tokens, num_neurons]
        # A neuron's contribution is its |activation| times the norm of its down_proj column.
        contribution = activations.abs() * down_proj.weight.float().norm(dim=0)

        # Rows are tokens and columns are neurons, so every step works per token over dim 1.
        # Rank neurons by contribution (sort uses the last dim by default)
        contribution, sorted_neuron_ids = contribution.sort(descending=True)
        # Share of the token's total contribution, so each row sums to 1
        contribution_share = contribution / contribution.sum(dim=1, keepdim=True)
        # Fewest top neurons that reach the threshold:
        # all whose running total is still short of it, plus the one that crosses it
        covered_so_far = contribution_share.cumsum(dim=1)
        neurons_per_token = (covered_so_far < contribution_threshold).sum(dim=1) + 1
        # Share actually covered by the kept neurons, at least the threshold
        covered = covered_so_far.gather(1, neurons_per_token[:, None] - 1)[:, 0]

        # Per token, its first neurons_per_token sorted neurons, flattened in token order
        rank = torch.arange(sorted_neuron_ids.shape[1], device=sorted_neuron_ids.device)
        kept_neuron_ids = sorted_neuron_ids[rank < neurons_per_token[:, None]]
        layers[layer] = ActiveNeurons(covered, neurons_per_token, kept_neuron_ids)

    handles = [
        down_proj.register_forward_pre_hook(partial(hook, layer=layer))
        for layer, down_proj in enumerate(down_projs)
    ]
    try:
        yield layers
    finally:
        for handle in handles:
            handle.remove()


def run_inference(
    *,
    llm: Any,  # noqa: ANN401
    tokens: list[int],
    positions: list[int],
    contribution_threshold: float,
) -> tuple[np.ndarray, np.ndarray, dict[int, ActiveNeurons]]:
    # The sequence in chunks through the cache, so memory stays bounded however long it is.
    cache = DynamicCache(config=llm.config.get_text_config())
    top, chunks = [], []
    with torch.inference_mode():
        for start in range(0, len(tokens), LOGITS_CHUNK):
            chunk = tokens[start : start + LOGITS_CHUNK]
            chunk_positions = [p - start for p in positions if start <= p < start + len(chunk)]
            # The forward fills layers with the chunk's chosen tokens' active neurons on the way.
            with register_active_neuron_hooks(
                llm=llm, positions=chunk_positions, contribution_threshold=contribution_threshold
            ) as layers:
                hidden = llm.model.language_model(
                    input_ids=torch.tensor([chunk], device="cuda"),
                    past_key_values=cache,
                    use_cache=True,
                ).last_hidden_state[0]
            chunks.append(layers)
            top.append(llm.lm_head(hidden).float().log_softmax(dim=-1).topk(TOP_LOGPROBS))
    # Per token, the top log-probs and their token ids.
    values = torch.cat([t.values for t in top]).cpu().numpy()
    indices = torch.cat([t.indices for t in top]).int().cpu().numpy()
    layers = {
        layer: ActiveNeurons(
            covered=torch.cat([chunk[layer].covered for chunk in chunks]),
            active_count=torch.cat([chunk[layer].active_count for chunk in chunks]),
            neuron_ids=torch.cat([chunk[layer].neuron_ids for chunk in chunks]),
        )
        for layer in chunks[0]
    }
    return values, indices, layers


def neurons_schema(*, num_layers: int) -> pa.Schema:
    return pa.schema(
        [
            ("sample", pa.string()),
            ("token", pa.int32()),
            ("text", pa.string()),
            *((layer_column(layer=layer), LAYER_TYPE) for layer in range(num_layers)),
        ]
    )


def save_neurons(  # noqa: PLR0913
    *,
    pool: ThreadPoolExecutor,
    writer: pq.ParquetWriter,
    sample: str | None,
    tokenizer: Any,  # noqa: ANN401
    tokens: list[int],
    positions: list[int],
    layers: dict[int, ActiveNeurons],
) -> Future[None]:
    # One row per chosen token, with one column per layer.
    # One copy to the CPU per field, ordered by layer and then token.
    covered = torch.stack([active.covered for active in layers.values()]).round(decimals=3)
    covered = covered.half().cpu().numpy()
    counts = torch.stack([active.active_count for active in layers.values()])
    counts = counts.to(torch.uint16).cpu().numpy()
    neuron_ids = torch.cat([active.neuron_ids for active in layers.values()])
    neuron_ids = neuron_ids.to(torch.uint16).cpu().numpy()
    # int32, since Arrow list offsets are int32 and uint16 would overflow.
    offsets = np.insert(counts.cumsum(dtype=np.int32), 0, 0)
    n = len(positions)
    columns = {
        layer_column(layer=layer): pa.StructArray.from_arrays(
            [
                covered[layer],
                counts[layer],
                pa.ListArray.from_arrays(offsets[layer * n : (layer + 1) * n + 1], neuron_ids),
            ],
            fields=list(LAYER_TYPE),
        )
        for layer in layers
    }
    rows = {
        "sample": [sample] * n,
        "token": positions,
        "text": [tokenizer.decode([tokens[position]]) for position in positions],
        **columns,
    }
    return pool.submit(writer.write_table, pa.table(rows, schema=writer.schema))


def save_logits(*, file: zipfile.ZipFile, logits: dict[str, np.ndarray]) -> None:
    # The entries np.savez writes, so np.load reads the file as before.
    for name, array in logits.items():
        with file.open(f"{name}.npy", "w", force_zip64=True) as entry:
            np.lib.format.write_array(entry, array)


def neuron_uid(*, layer: int, neuron: int, neurons_per_layer: int) -> int:
    return layer * neurons_per_layer + neuron


def save_shared_expert(
    *, path: Path, active_counts: torch.Tensor, tokens: int, shared_threshold: float
) -> list[list[int]]:
    # Per layer, the neurons active for at least shared_threshold of the captured tokens.
    is_shared = active_counts >= shared_threshold * tokens  # [num_layers, num_neurons]
    layers = [
        [
            neuron_uid(layer=layer, neuron=neuron, neurons_per_layer=is_shared.shape[1])
            for neuron in neurons.nonzero().flatten().tolist()
        ]
        for layer, neurons in enumerate(is_shared)
    ]
    path.write_text(json.dumps({"count": [len(ids) for ids in layers], "neuron_ids": layers}))
    return layers


def replay_run(  # noqa: PLR0913
    *,
    model: str,
    log_dir: Path,
    out_dir: Path,
    contribution_threshold: float,
    activation_tokens: int,
    shared_threshold: float,
) -> ReplayResult:
    tokenizer = AutoTokenizer.from_pretrained(model)
    llm = load_model(model=model)
    neurons_path = out_dir / "neurons.parquet"
    count = tokens_per_sample(log_dir=log_dir, activation_tokens=activation_tokens)
    # Per layer and neuron, the number of captured tokens it was active for.
    text_config = llm.config.get_text_config()
    active_counts = torch.zeros(
        text_config.num_hidden_layers, text_config.intermediate_size, dtype=torch.int, device="cuda"
    )
    captured_tokens = 0
    # One file each for neurons and logits, since many small files are slow on the share.
    writer = pq.ParquetWriter(
        neurons_path, neurons_schema(num_layers=text_config.num_hidden_layers), compression="zstd"
    )
    logits_file = zipfile.ZipFile(out_dir / "logits.npz", "w")
    # One thread writes both sample by sample, so the replay doesn't wait on the share.
    pool = ThreadPoolExecutor(max_workers=1)
    writes: list[Future[None]] = []

    for info in list_eval_logs(str(log_dir)):
        for sample in read_eval_log_samples(
            info, all_samples_required=False, resolve_attachments="full"
        ):
            if sample.error:
                continue
            tokens, prompt_tokens = tokenize(tokenizer=tokenizer, event=final_event(sample=sample))
            answer = range(prompt_tokens, len(tokens))
            positions = choose_positions(seed=sample.uuid, answer=answer, count=count)
            values, indices, layers = run_inference(
                llm=llm,
                tokens=tokens,
                positions=positions,
                contribution_threshold=contribution_threshold,
            )
            logits: dict[str, np.ndarray] = {}
            logits[f"{sample.uuid}.token_ids"] = np.array(tokens, dtype=np.int32)
            logits[f"{sample.uuid}.values"] = values
            logits[f"{sample.uuid}.indices"] = indices
            write = save_neurons(
                pool=pool,
                writer=writer,
                sample=sample.uuid,
                tokenizer=tokenizer,
                tokens=tokens,
                positions=positions,
                layers=layers,
            )
            writes += [write, pool.submit(save_logits, file=logits_file, logits=logits)]
            for layer, active in layers.items():
                active_counts[layer] += active.neuron_ids.bincount(minlength=active_counts.shape[1])
            captured_tokens += len(positions)

    shared_neuron_ids = save_shared_expert(
        path=out_dir / "shared_expert.json",
        active_counts=active_counts,
        tokens=captured_tokens,
        shared_threshold=shared_threshold,
    )
    table = Table("Layer", "Neurons", "Mean active/token", "Shared", box=box.MARKDOWN)
    for layer in range(len(shared_neuron_ids)):
        table.add_row(
            str(layer),
            str(text_config.intermediate_size),
            f"{active_counts[layer].sum() / captured_tokens:.1f}",
            str(len(shared_neuron_ids[layer])),
        )
    # Recorded, so the log dir keeps the same Markdown table as the console.
    console = Console(record=True)
    console.print(table)
    console.save_text(str(log_dir / "experts.md"))
    # Printed first, since this waits for the queued writes and raises a failed one's error.
    pool.shutdown()
    for write in writes:
        write.result()
    writer.close()
    logits_file.close()
    return ReplayResult(
        neurons_path=neurons_path,
        shared_neuron_ids=shared_neuron_ids,
        neurons_per_layer=text_config.intermediate_size,
        params_per_neuron=3 * text_config.hidden_size,
        non_ffn_params=sum(
            param.numel()
            for name, param in llm.named_parameters()
            if ".mlp." not in name and "visual" not in name
        ),
    )
