import json
import os
import random
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum, StrEnum
from pathlib import Path
from typing import cast

import torch
from huggingface_hub.utils import disable_progress_bars
from inspect_ai.log import EvalLogInfo, EvalSample, list_eval_logs, read_eval_log_samples
from torch import nn
from transformers import AutoConfig, AutoTokenizer, PreTrainedModel

from shared import MoeConfig
from utils.constants import SEED
from utils.log import logger


class Mlp(nn.Module):
    """Types of the dense MLP's layers, which PyTorch does not declare."""

    act_fn: nn.Module
    gate_proj: nn.Linear
    up_proj: nn.Linear
    down_proj: nn.Linear


class Stage(StrEnum):
    CALIBRATION = "calibration"
    EXPERTS = "experts"
    ROUTERS = "routers"
    EXPORT = "export"


class SampleSplit(Enum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


STAGE_RESULTS = {
    Stage.CALIBRATION: "inspect",
    Stage.EXPERTS: "clusters.pt",
    Stage.ROUTERS: "routers.pt",
}
SPLIT_PERCENT = {SampleSplit.TRAIN: 80, SampleSplit.VALIDATION: 10, SampleSplit.TEST: 10}


def reuse_results(*, log: Path, stage: Stage) -> None:
    """Hard link the results up to this stage from the latest run that has them."""
    names = ["results.json", *STAGE_RESULTS.values()][: list(Stage).index(stage) + 2]
    runs = [
        run
        for run in log.parents[1].glob("*/*")
        if all((run / name).exists() for name in names) and _calibration_succeeded(run=run)
    ]
    if not runs:
        raise ValueError(f"No run to resume from after {stage}")
    latest = max(runs, key=lambda run: run.name)
    logger.info("reusing results from %s", latest)
    subprocess.run(["cp", "-al", *(latest / name for name in names), log], check=True)  # noqa: S607


def latest_export(*, config: MoeConfig) -> str:
    # The export adds the experts to its config last, so they mark a complete one.
    runs = [
        run.name
        for run in config.log.parent.iterdir()
        if (path := config.data.with_name(run.name) / "model" / "config.json").exists()
        and "num_experts" in path.read_text()
    ]
    if not runs:
        raise ValueError("No exported model to resume from")
    latest = max(runs)
    logger.info("reusing the export of %s", latest)
    return latest


def _calibration_succeeded(*, run: Path) -> bool:
    results = json.loads((run / "results.json").read_text())
    return bool(results) and all(result["status"] == "success" for result in results)


def log_active_parameters(*, config: MoeConfig) -> None:
    with torch.device("meta"):
        hf_config = AutoConfig.from_pretrained(config.model)
        model = config.architecture.auto_class.from_config(hf_config)
    decoder = model.get_decoder()
    total = decoder.num_parameters() + model.lm_head.weight.numel()  # without a vision tower
    idle_neurons = (config.experts - config.active_experts) * config.expert_width
    idle = sum(
        idle_neurons * weight.numel() // layer.mlp.down_proj.in_features
        for layer in decoder.layers
        for weight in layer.mlp.parameters()
    )
    active = total - idle
    logger.info(
        "%.1fB of %.1fB parameters active (%.0f%%)", active / 1e9, total / 1e9, 100 * active / total
    )


@contextmanager
def tf32() -> Iterator[None]:
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False


def load_model(*, config: MoeConfig) -> PreTrainedModel:
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    disable_progress_bars()
    return config.architecture.auto_class.from_pretrained(
        config.model,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="kernels-community/flash-attn2",
    ).eval()


def decoder_layers(*, model: PreTrainedModel) -> nn.ModuleList:
    return cast("nn.ModuleList", model.get_decoder().layers)


def dense_mlps(*, model: PreTrainedModel) -> list[Mlp]:
    return [cast("Mlp", layer.mlp) for layer in decoder_layers(model=model)]


def load_samples(*, config: MoeConfig, inspect_dir: Path) -> dict[SampleSplit, list[list[int]]]:
    logs = sorted(list_eval_logs(str(inspect_dir)), key=lambda log: log.name)
    tasks = [_split_task(log=log) for log in logs]
    samples = {
        split: _balance_tasks(
            tasks=[task[split] for task in tasks],
            budget=config.train_tokens * percent // SPLIT_PERCENT[SampleSplit.TRAIN],
        )
        for split, percent in SPLIT_PERCENT.items()
    }
    for split, conversations in samples.items():
        if not conversations:
            raise ValueError(f"No recorded model token IDs left for {split.value} in {inspect_dir}")
        marks = torch.cat(mark_assistant_tokens(config=config, samples=conversations))
        assistant = int(marks.sum())
        logger.info(
            "%s: %s assistant tokens and %s other tokens",
            split.value,
            f"{assistant:,}",
            f"{len(marks) - assistant:,}",
        )
    return samples


def mark_assistant_tokens(*, config: MoeConfig, samples: list[list[int]]) -> list[torch.Tensor]:
    tokenizer = AutoTokenizer.from_pretrained(config.model)
    header = tokenizer.encode(config.architecture.assistant_start, add_special_tokens=False)
    turn_end = tokenizer.convert_tokens_to_ids(config.architecture.assistant_end)
    marks = []
    for tokens in samples:
        written, writing = [], False
        for position, token in enumerate(tokens, start=1):
            written.append(writing)
            if token == turn_end:
                writing = False
            elif tokens[max(0, position - len(header)) : position] == header:
                writing = True
        marks.append(torch.tensor(written))
    return marks


def weigh_tokens(*, config: MoeConfig, samples: list[list[int]]) -> list[torch.Tensor]:
    # Each position predicts the next token. The first mark is never set, so the last weight is one.
    return [
        torch.where(written.roll(-1), config.assistant_weight, 1.0)
        for written in mark_assistant_tokens(config=config, samples=samples)
    ]


def _split_task(*, log: EvalLogInfo) -> dict[SampleSplit, list[list[int]]]:
    samples = read_eval_log_samples(log, all_samples_required=False)
    conversations = [tokens for sample in samples if (tokens := _last_tokens(sample=sample))]
    random.Random(SEED).shuffle(conversations)  # noqa: S311
    train = len(conversations) * SPLIT_PERCENT[SampleSplit.TRAIN] // 100
    validation = len(conversations) * SPLIT_PERCENT[SampleSplit.VALIDATION] // 100
    return {
        SampleSplit.TRAIN: conversations[:train],
        SampleSplit.VALIDATION: conversations[train : train + validation],
        SampleSplit.TEST: conversations[train + validation :],
    }


def _balance_tasks(*, tasks: list[list[list[int]]], budget: int) -> list[list[int]]:
    samples = []
    smallest_first = sorted(tasks, key=lambda conversations: sum(map(len, conversations)))
    for index, conversations in enumerate(smallest_first):
        share = budget // (len(tasks) - index)
        kept = _fit_budget(conversations=conversations, budget=share)
        samples += kept
        budget -= sum(map(len, kept))
    return samples


def _fit_budget(*, conversations: list[list[int]], budget: int) -> list[list[int]]:
    result = []
    shortest_first = sorted(conversations, key=len)
    for index, tokens in enumerate(shortest_first):
        share = budget // (len(shortest_first) - index)
        if kept := tokens[:share]:
            result.append(kept)
            budget -= len(kept)
    return result


def _last_tokens(*, sample: EvalSample) -> list[int]:
    for event in reversed(sample.events):
        if event.event != "model" or event.origin not in (None, "agent") or event.error:
            continue
        if not event.call or event.call.error:
            continue
        match event.call.response:
            case {
                "prompt_token_ids": list() as prompt,
                "choices": [{"token_ids": list() as output}, *_],
            }:
                return cast("list[int]", prompt + output)
    return []
