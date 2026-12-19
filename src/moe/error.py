import sys
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from rich.console import Console
from rich.progress import Progress
from rich.table import Table
from transformers import DynamicCache, PreTrainedModel

from moe.shared import CHUNK, Adapter, MoeLayer, calibration_samples, route
from moe.shared.samples import Samples
from shared import MoeConfig
from utils.log import logger

# Dense tokens per position kept for the KL, the rest of their probability counts as one token.
TOP_TOKENS = 64
PART = 512  # positions whose float logits are compared at once, so they fit in memory


def log_error(  # noqa: PLR0913
    *,
    model: PreTrainedModel,
    assignments: list[torch.Tensor],
    config: MoeConfig,
    errors: dict[str, dict[str, Any]],
    step: str,
    adapters: list[Adapter] | None = None,
) -> None:
    """Add the step's column to errors and log them all: per layer the error on the held out
    tokens of shared + routed experts chosen by a perfect router, or by the tuned adapters, and
    the KL of the logits from dense."""
    logger.info(f"{step} error")
    samples = calibration_samples(config=config, split="test")
    with _layers(
        model=model, assignments=assignments, config=config, adapters=adapters, measure=True
    ) as layers:
        logit_error = _logit_error(model=model, layers=layers, samples=samples)
    tokens: dict[str, int] = {}
    for task, sample in samples:
        tokens[task] = tokens.get(task, 0) + len(sample)
    layer_metrics = [layer.metrics() for layer in layers]
    errors[step] = {"tokens": tokens, "layers": layer_metrics, "logit_error": logit_error}
    _log_errors(errors=errors, config=config)
    for group in ("tasks", "margins"):
        for name, metrics in logit_error[group].items():
            logger.info(
                "%s %s: %d tokens, same top %.2f%%, KL %.3f",
                group,
                name,
                metrics["tokens"],
                metrics["same"] * 100,
                metrics["kl"],
            )


@contextmanager
def _layers(
    *,
    model: PreTrainedModel,
    assignments: list[torch.Tensor],
    config: MoeConfig,
    adapters: list[Adapter] | None,
    measure: bool = False,
) -> Iterator[list["_LayerError"]]:
    layers = []
    try:
        for layer, assignment, adapter in zip(
            model.model.layers, assignments, adapters or [None] * len(assignments), strict=True
        ):
            layers.append(
                _LayerError(
                    mlp=layer.mlp,
                    assignment=assignment,
                    config=config,
                    adapter=adapter,
                    measure=measure,
                )
            )
        yield layers
    finally:
        for layer in layers:
            layer.remove()


def evaluate(  # noqa: PLR0913
    *,
    model: PreTrainedModel,
    assignments: list[torch.Tensor],
    config: MoeConfig,
    adapters: list[Adapter],
    samples: Samples,
    restore: range = range(0),
) -> dict[str, Any]:
    """Evaluate the same prefixes with dense MLPs restored in an optional block."""
    with _layers(model=model, assignments=assignments, config=config, adapters=adapters) as layers:
        for index in restore:
            layers[index].remove()
        return _logit_error(model=model, layers=layers, samples=samples)


def _log_errors(*, errors: dict[str, dict[str, Any]], config: MoeConfig) -> None:
    """Log one column per step: the error per layer, then its mean and the logit error."""
    table = Table("Layer", *errors, title=f"Error, k={config.active_experts}")
    rows = torch.tensor(
        [[layer["error"] for layer in step["layers"]] for step in errors.values()]
    ).T
    for index, row in enumerate(rows):
        table.add_row(str(index), *(f"{value:.1%}" for value in row))
    table.add_section()
    table.add_row("mean", *(f"{value:.1%}" for value in rows.mean(dim=0)))
    table.add_section()
    table.add_row("KL", *(f"{step['logit_error']['kl']:.3f}" for step in errors.values()))
    table.add_row("same top", *(f"{step['logit_error']['same']:.1%}" for step in errors.values()))
    Console().print(table)


def _logit_error(
    *, model: PreTrainedModel, layers: list["_LayerError"], samples: list[tuple[str, list[int]]]
) -> dict[str, Any]:
    """Return the mean KL from dense and the share of the same top token."""
    # Accumulate token counts, matches and divergence on device.
    tasks = defaultdict(lambda: torch.zeros(3, device=model.device, dtype=torch.float64))
    edges = torch.tensor([0.1, 0.5, 1.0, 2.0], device=model.device)
    margins = edges.new_zeros((len(edges) + 1, 3), dtype=torch.float64)
    # The progress bar goes to the terminal only, not into console.log.
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    bar = progress.add_task("error", total=2 * sum(len(tokens) for _, tokens in samples))
    with torch.inference_mode(), progress:
        for task, tokens in samples:
            # A whole dense pass and then a whole MoE pass, so only one cache is on the GPU.
            for layer in layers:
                layer.route = False
            dense = []
            for logits in _forward(model=model, tokens=tokens):
                dense += [dense_top(logits=part) for part in logits.split(PART)]
                progress.update(bar, description=f"error {task}", advance=len(logits))
            for layer in layers:
                layer.route = True
            parts = (
                part
                for logits in _forward(model=model, tokens=tokens)
                for part in logits.split(PART)
            )
            for part, (top, indices) in zip(parts, dense, strict=True):
                log = part.float().log_softmax(-1)
                divergence = kl(log=log, top=top, indices=indices)
                same = log.argmax(-1) == indices[:, 0]
                stats = torch.stack((torch.ones_like(divergence), same, divergence), dim=1).double()
                tasks[task] += stats.sum(0)
                bucket = torch.bucketize(top[:, 0] - top[:, 1], edges)
                margins.index_add_(0, bucket, stats)
                progress.update(bar, advance=len(part))

    def summary(*, values: torch.Tensor) -> dict[str, float]:
        count, same, divergence = values.tolist()
        return {"tokens": int(count), "kl": divergence / count, "same": same / count}

    labels = ("<=0.1", "0.1-0.5", "0.5-1", "1-2", ">2")
    return {
        **summary(values=margins.sum(0)),
        "tasks": {k: summary(values=v) for k, v in tasks.items()},
        "margins": {k: summary(values=v) for k, v in zip(labels, margins, strict=True) if v[0]},
    }


def dense_top(*, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Use argmax's first-index tie break while keeping the top-k set duplicate-free."""
    log = logits.float().log_softmax(-1)
    top, indices = log.topk(TOP_TOKENS)
    winner = log.argmax(-1, keepdim=True)
    indices = torch.where(indices == winner, indices[:, :1], indices)
    indices[:, :1] = winner
    return top, indices


def _forward(*, model: PreTrainedModel, tokens: list[int]) -> Iterator[torch.Tensor]:
    """Yield the logits of every chunk of the tokens, run through one cache."""
    cache = DynamicCache(config=model.config)
    for offset in range(0, len(tokens), CHUNK):
        chunk = torch.tensor([tokens[offset : offset + CHUNK]], device=model.device)
        yield model(input_ids=chunk, past_key_values=cache).logits[0]


def kl(*, log: torch.Tensor, top: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Return per-position KL from dense over its top tokens and the rest of the vocabulary."""
    chosen = log.gather(-1, indices)
    dense, moe = (
        torch.cat([values, (1 - values.exp().sum(-1, keepdim=True)).clamp_min(1e-12).log()], -1)
        for values in (top, chosen)
    )
    return torch.nn.functional.kl_div(moe, dense, reduction="none", log_target=True).sum(-1)


class _LayerError(MoeLayer):
    """Compares the dense MLP output with shared + the top routed experts of every token in the
    dense pass, and replaces it with them in the MoE pass."""

    def __init__(
        self,
        *,
        mlp: torch.nn.Module,
        assignment: torch.Tensor,
        config: MoeConfig,
        adapter: Adapter | None,
        measure: bool,
    ) -> None:
        super().__init__(mlp=mlp, assignment=assignment, config=config, adapter=adapter)
        device = self._down_proj.weight.device
        self._measure_layers = measure
        self._router = adapter.router if adapter else None
        # On the GPU, so measuring never waits for it.
        self._error = torch.zeros((), device=device)
        self._norm = torch.zeros((), device=device)
        self._overlap = torch.zeros((), device=device)
        # The perfect router's scores of the chosen and of the perfect experts.
        self._captured = torch.zeros((), device=device)
        self._best = torch.zeros((), device=device)
        self._usage = torch.zeros(config.experts, dtype=torch.int64, device=device)
        self.route = False  # whether the experts' output replaces the dense one
        self._hooks.append(self._down_proj.register_forward_hook(self._measure))

    def _measure(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor | None:
        if not self.route and not self._measure_layers:
            self._clear_stashed()
            return None
        activations = inputs[0][0]
        if not self.route or not self._router:
            scores = self.scores(activations=activations)[:, :-1]
            perfect, weights = route(scores=scores, active=self._active, weighted=False)
            chosen = perfect
        if self._router:
            chosen, weights = route(scores=self._router(self._inputs.float()), active=self._active)
        moe = self.moe(down_proj=down_proj, activations=activations, weights=weights)
        self._clear_stashed()
        if self.route:
            return moe.to(output.dtype)[None]
        dense = output[0].float()
        self._error += (dense - moe).square().sum()
        self._norm += dense.square().sum()
        self._overlap += (chosen[:, :, None] == perfect[:, None, :]).sum()
        self._captured += scores.gather(1, chosen).sum()
        self._best += scores.gather(1, perfect).sum()
        self._usage += chosen.flatten().bincount(minlength=len(self._usage))
        return None

    def metrics(self) -> dict[str, Any]:
        result = {
            "active_experts": self._active,
            "error": (self._error / self._norm.clamp_min(1e-8)).sqrt().item(),
            "expert_usage": self._usage.tolist(),
        }
        if self._router:
            result["topk_recall"] = (self._overlap / self._usage.sum()).item()
            result["score_recall"] = (self._captured / self._best.clamp_min(1e-8)).item()
        return result
