import copy
import json
import random
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from inspect_ai.event import ModelEvent
from inspect_ai.log import EvalSample, list_eval_logs, read_eval_log_samples
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

# Top log-probs per token, since the full vocabulary is too big to store.
TOP_LOGPROBS = 32
# Tokens per lm_head call, since the full-vocabulary logits of a whole sample don't fit.
LOGITS_CHUNK = 4096


@dataclass(frozen=True)
class LayerActivation:
    layer: int
    covered: float
    active_count: int
    neuron_ids: list[int]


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
        for sample in read_eval_log_samples(info, all_samples_required=False)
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
) -> Iterator[list[list[LayerActivation]]]:
    # Hooks for one sample's forward, so each knows its positions and nothing outlives the block.
    # Yields per layer one LayerActivation per chosen token, filled by the forward.
    down_projs = [m for name, m in llm.named_modules() if name.endswith("mlp.down_proj")]
    layers: list[list[LayerActivation]] = [[] for _ in down_projs]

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

        # Cut to the widest token first, so tolist doesn't convert all neurons
        kept_neuron_ids = sorted_neuron_ids[:, : neurons_per_token.max()].tolist()
        layers[layer] = [
            LayerActivation(layer=layer, covered=share, active_count=count, neuron_ids=ids[:count])
            for ids, count, share in zip(
                kept_neuron_ids, neurons_per_token.tolist(), covered.tolist(), strict=True
            )
        ]

    handles = [
        down_proj.register_forward_pre_hook(partial(hook, layer=layer))
        for layer, down_proj in enumerate(down_projs)
    ]
    try:
        yield layers
    finally:
        for handle in handles:
            handle.remove()


def run_inference(*, llm: Any, tokens: list[int]) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN401
    # One forward over the whole sequence, which also runs any registered hooks.
    with torch.inference_mode():
        hidden = llm.model(input_ids=torch.tensor([tokens], device="cuda")).last_hidden_state[0]
        top = [
            llm.lm_head(h).float().log_softmax(dim=-1).topk(TOP_LOGPROBS)
            for h in hidden.split(LOGITS_CHUNK)
        ]
    # Per token, the top log-probs and their token ids.
    values = torch.cat([t.values for t in top]).half().cpu().numpy()
    indices = torch.cat([t.indices for t in top]).int().cpu().numpy()
    return values, indices


def save_neurons(
    *,
    path: Path,
    tokenizer: Any,  # noqa: ANN401
    tokens: list[int],
    positions: list[int],
    layers: list[list[LayerActivation]],
) -> None:
    # One row per chosen token, with one LayerActivation per layer.
    per_token = zip(*layers, strict=True)
    rows = [
        {
            "token": position,
            "text": tokenizer.decode([tokens[position]]),
            "active_neuron_matrix": [asdict(activation) for activation in token_layers],
        }
        for position, token_layers in zip(positions, per_token, strict=True)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)


def neuron_uid(*, layer: int, neuron: int, neurons_per_layer: int) -> int:
    return layer * neurons_per_layer + neuron


def save_shared_expert(
    *, path: Path, active_counts: torch.Tensor, tokens: int, shared_threshold: float
) -> None:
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


def replay_run(  # noqa: PLR0913
    *,
    model: str,
    log_dir: Path,
    out_dir: Path,
    contribution_threshold: float,
    activation_tokens: int,
    shared_threshold: float,
) -> None:
    tokenizer = AutoTokenizer.from_pretrained(model)
    llm = load_model(model=model)
    neurons_dir, logits_dir = out_dir / "neurons", out_dir / "logits"
    neurons_dir.mkdir(exist_ok=True)
    logits_dir.mkdir(exist_ok=True)
    count = tokens_per_sample(log_dir=log_dir, activation_tokens=activation_tokens)
    # Per layer and neuron, the number of captured tokens it was active for.
    text_config = llm.config.get_text_config()
    active_counts = torch.zeros(text_config.num_hidden_layers, text_config.intermediate_size)
    captured_tokens = 0

    for info in list_eval_logs(str(log_dir)):
        for sample in read_eval_log_samples(
            info, all_samples_required=False, resolve_attachments="full"
        ):
            if sample.error:
                continue
            tokens, prompt_tokens = tokenize(tokenizer=tokenizer, event=final_event(sample=sample))
            answer = range(prompt_tokens, len(tokens))
            positions = choose_positions(seed=sample.uuid, answer=answer, count=count)
            # The forward fills layers with the chosen tokens' active neurons on the way.
            with register_active_neuron_hooks(
                llm=llm, positions=positions, contribution_threshold=contribution_threshold
            ) as layers:
                values, indices = run_inference(llm=llm, tokens=tokens)
            np.savez(
                logits_dir / f"{sample.uuid}.npz",
                token_ids=np.array(tokens, dtype=np.int32),
                values=values,
                indices=indices,
            )
            save_neurons(
                path=neurons_dir / f"{sample.uuid}.parquet",
                tokenizer=tokenizer,
                tokens=tokens,
                positions=positions,
                layers=layers,
            )
            for layer, activations in enumerate(layers):
                for activation in activations:
                    active_counts[layer, activation.neuron_ids] += 1
            captured_tokens += len(positions)

    save_shared_expert(
        path=out_dir / "shared_expert.json",
        active_counts=active_counts,
        tokens=captured_tokens,
        shared_threshold=shared_threshold,
    )
