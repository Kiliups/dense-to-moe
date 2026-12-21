import json
import os
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator
from dataclasses import asdict
from typing import Any, override

import torch
from rich.console import Console
from rich.table import Table
from transformers import DynamicCache, PreTrainedModel

from moe.layer import Adapter, Layer, Moe, MoeMlp, install_all, route
from moe.model import chunks
from moe.samples import Sample
from utils.log import logger, terminal_progress

TOP_TOKENS = 64
PART = 512
MARGIN_EDGES = (0.1, 0.5, 1.0, 2.0)
MARGIN_LABELS = ("<=0.1", "0.1-0.5", "0.5-1", "1-2", ">2")

type Metrics = dict[str, Any]
type DenseCache = dict[tuple[int, ...], list[tuple[torch.Tensor, torch.Tensor]]]


class Evaluator:
    def __init__(self, *, moe: Moe, samples: list[Sample]) -> None:
        self.moe = moe
        self.samples = samples
        self.tokens = Counter[str]()
        for task, tokens, _ in samples:
            self.tokens[task] += len(tokens)
        self.steps: dict[str, Metrics] = {}
        self._dense: DenseCache = {}

    def measure(self, *, step: str, adapters: list[Adapter] | None = None) -> None:
        logger.info(f"{step} error")
        layers = self._layers(adapters=adapters, measure=True)
        logit_error = _logit_error(
            model=self.moe.model, layers=layers, samples=self.samples, cache=self._dense
        )
        self.steps[step] = {
            "layers": [layer.metrics() for layer in layers],
            "logit_error": logit_error,
        }
        self._print_table()
        for group, named in (
            ("tasks", logit_error["tasks"]),
            ("assistant", logit_error["assistant"]["tasks"]),
            ("margins", logit_error["margins"]),
        ):
            for name, metrics in named.items():
                logger.info(
                    "%s %s: %d tokens, same top %.2f%%, KL %.3f",
                    group,
                    name,
                    metrics["tokens"],
                    metrics["same"] * 100,
                    metrics["kl"],
                )

    def logit_error(
        self, *, adapters: list[Adapter], samples: list[Sample], restore: Collection[int] = ()
    ) -> Metrics:
        layers = self._layers(adapters=adapters, measure=False, restore=restore)
        return _logit_error(model=self.moe.model, layers=layers, samples=samples, cache=self._dense)

    @torch.inference_mode()
    def cache_reference(self) -> None:
        # A resumed run can skip every dense pass. Export overwrites the dense weights.
        for _, tokens, _ in self.samples:
            key = tuple(tokens)
            if key not in self._dense:
                self._dense[key] = _reference(model=self.moe.model, tokens=tokens)

    def measure_int4(self) -> None:
        metrics = _logit_error(
            model=self.moe.model, layers=[], samples=self.samples, cache=self._dense
        )
        self.steps["int4"] = {"logit_error": metrics}
        for name, values in (("all", metrics), ("assistant", metrics["assistant"])):
            logger.info(
                "INT4 %s tokens: same top %.2f%%, KL %.3f", name, 100 * values["same"], values["kl"]
            )

    def save(self) -> None:
        metrics = {
            "commit": os.environ["COMMIT"],
            "config": asdict(self.moe.config),
            "tokens": self.tokens,
            "steps": self.steps,
        }
        (self.moe.config.log / "moe.json").write_text(json.dumps(metrics, indent=2, default=str))

    def _layers(
        self, *, adapters: list[Adapter] | None, measure: bool, restore: Collection[int] = ()
    ) -> list["_MeasuredMlp"]:
        layers = self.moe.layers
        paired = zip(
            layers, adapters if adapters is not None else [None] * len(layers), strict=True
        )
        return [
            _MeasuredMlp(layer=layer, adapter=adapter, measure=measure)
            for index, (layer, adapter) in enumerate(paired)
            if index not in restore
        ]

    def _print_table(self) -> None:
        steps = self.steps.values()
        table = Table("Layer", *self.steps, title=f"Error, k={self.moe.config.active_experts}")
        rows = torch.tensor([[layer["error"] for layer in step["layers"]] for step in steps]).T
        for index, row in enumerate(rows):
            table.add_row(str(index), *(f"{value:.1%}" for value in row))
        table.add_section()
        table.add_row("mean", *(f"{value:.1%}" for value in rows.mean(dim=0)))
        table.add_section()
        table.add_row("KL", *(f"{step['logit_error']['kl']:.3f}" for step in steps))
        table.add_row("same top", *(f"{step['logit_error']['same']:.1%}" for step in steps))
        table.add_row(
            "assistant same top",
            *(f"{step['logit_error']['assistant']['same']:.1%}" for step in steps),
        )
        Console().print(table)


class _MeasuredMlp(MoeMlp):
    def __init__(self, *, layer: Layer, adapter: Adapter | None, measure: bool) -> None:
        super().__init__(layer=layer, adapter=adapter)
        self.measure = measure
        self.routing = False
        device = self.neuron_experts.device
        self.error = torch.zeros((), device=device)
        self.norm = torch.zeros((), device=device)
        self.overlap = torch.zeros((), device=device)
        self.captured_score = torch.zeros((), device=device)
        self.best_score = torch.zeros((), device=device)
        self.usage = torch.zeros(layer.config.experts, dtype=torch.int64, device=device)

    @override
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.routing:
            return super().forward(hidden)
        if not self.measure:
            return self.mlp(hidden)
        chunk = self.chunk(hidden=hidden)
        dense = self.mlp.down_proj(chunk.activations)
        scores = self.scores(activations=chunk.activations)
        perfect, weights = route(scores=scores, active=self.active, weighted=False)
        chosen = perfect
        if self.adapter:
            chosen, weights = self.choose(chunk=chunk)
        reference = dense.float()
        self.error += (reference - self.moe(chunk=chunk, weights=weights)).square().sum()
        self.norm += reference.square().sum()
        self.overlap += (chosen[:, :, None] == perfect[:, None, :]).sum()
        self.captured_score += scores.gather(1, chosen).sum()
        self.best_score += scores.gather(1, perfect).sum()
        indices = chosen.flatten()
        self.usage.scatter_add_(0, indices, torch.ones_like(indices))
        return dense[None]

    def metrics(self) -> Metrics:
        metrics = {
            "active_experts": self.active,
            "error": (self.error / self.norm.clamp_min(1e-8)).sqrt().item(),
            "expert_usage": self.usage.tolist(),
        }
        if self.adapter:
            metrics["topk_recall"] = (self.overlap / self.usage.sum()).item()
            metrics["score_recall"] = (self.captured_score / self.best_score.clamp_min(1e-8)).item()
        return metrics


def _reference(
    *, model: PreTrainedModel, tokens: list[int]
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    reference = []
    for logits in _logits(model=model, tokens=tokens):
        for part in logits.split(PART):
            top, ids = dense_top(logits=part)
            reference.append((top.cpu(), ids.cpu()))
    return reference


def _logit_error(
    *,
    model: PreTrainedModel,
    layers: list[_MeasuredMlp],
    samples: list[Sample],
    cache: DenseCache,
) -> Metrics:
    tasks, assistant = (
        defaultdict(lambda: torch.zeros(3, device=model.device, dtype=torch.float64))
        for _ in range(2)
    )
    edges = torch.tensor(MARGIN_EDGES, device=model.device)
    margins = edges.new_zeros((len(edges) + 1, 3), dtype=torch.float64)
    with install_all(mlps=layers), torch.inference_mode(), terminal_progress() as progress:
        bar = progress.add_task("error", total=2 * sum(len(tokens) for _, tokens, _ in samples))
        for task, tokens, written in samples:
            # Layer metrics always need a live dense pass. Validation only needs its top logits.
            key = tuple(tokens)
            if key not in cache or (layers and layers[0].measure):
                for layer in layers:
                    layer.routing = False
                cache[key] = _reference(model=model, tokens=tokens)
            dense = [(top.to(model.device), ids.to(model.device)) for top, ids in cache[key]]
            progress.update(bar, description=f"error {task}", advance=len(tokens))
            for layer in layers:
                layer.routing = True
            parts = (
                part
                for logits in _logits(model=model, tokens=tokens)
                for part in logits.split(PART)
            )
            masks = torch.tensor(written, device=model.device).split(PART)
            for part, (top, indices), mask in zip(parts, dense, masks, strict=True):
                log = part.float().log_softmax(-1)
                divergence = kl(log=log, top=top, indices=indices)
                same = log.argmax(-1) == indices[:, 0]
                stats = torch.stack((torch.ones_like(divergence), same, divergence), dim=1).double()
                tasks[task] += stats.sum(0)
                assistant[task] += stats[mask].sum(0)
                margins.index_add_(0, torch.bucketize(top[:, 0] - top[:, 1], edges), stats)
                progress.update(bar, advance=len(part))
    return {
        **_summary(stats=margins.sum(0)),
        "tasks": {task: _summary(stats=stats) for task, stats in tasks.items()},
        # Only the tokens that the model itself generates when it is deployed.
        "assistant": {
            **_summary(stats=torch.stack(list(assistant.values())).sum(0)),
            "tasks": {task: _summary(stats=stats) for task, stats in assistant.items() if stats[0]},
        },
        "margins": {
            label: _summary(stats=stats)
            for label, stats in zip(MARGIN_LABELS, margins, strict=True)
            if stats[0]
        },
    }


def _summary(*, stats: torch.Tensor) -> dict[str, float]:
    count, same, divergence = stats.tolist()
    return {"tokens": int(count), "kl": divergence / count, "same": same / count}


def _logits(*, model: PreTrainedModel, tokens: list[int]) -> Iterator[torch.Tensor]:
    cache = DynamicCache(config=model.config)
    for chunk in chunks(model=model, tokens=tokens):
        yield model(input_ids=chunk, past_key_values=cache).logits[0]


def dense_top(*, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    log = logits.float().log_softmax(-1)
    top, indices = log.topk(TOP_TOKENS)
    winner = log.argmax(-1, keepdim=True)
    indices = torch.where(indices == winner, indices[:, :1], indices)
    indices[:, :1] = winner
    return top, indices


def kl(*, log: torch.Tensor, top: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    chosen = log.gather(-1, indices)
    dense, moe = (
        torch.cat([values, (1 - values.exp().sum(-1, keepdim=True)).clamp_min(1e-12).log()], -1)
        for values in (top, chosen)
    )
    return torch.nn.functional.kl_div(moe, dense, reduction="none", log_target=True).sum(-1)
