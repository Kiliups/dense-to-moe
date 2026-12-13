import sys
from collections.abc import Iterator
from typing import Any

import torch
from rich.console import Console
from rich.progress import Progress
from rich.table import Table
from transformers import DynamicCache, PreTrainedModel

from moe.shared import CHUNK, Adapter, MoeLayer, calibration_samples, load_model, route
from shared import MoeConfig

# Dense tokens per position kept for the KL, the rest of their probability counts as one token.
TOP_TOKENS = 64
PART = 512  # positions whose float logits are compared at once, so they fit in memory


def log_router_error(
    *,
    assignments: list[torch.Tensor],
    config: MoeConfig,
    adapters: list[Adapter] | None = None,
    correction: bool = True,
) -> dict[str, Any]:
    """Log per layer the error on the held out tokens of shared + routed experts chosen by a
    perfect router, or by the tuned adapters (with or without the low-rank correction), and the
    KL of the logits from dense."""
    model = load_model(config=config)
    layers = [
        _LayerError(
            mlp=layer.mlp,
            assignment=assignment,
            config=config,
            adapter=adapter,
            correction=correction,
        )
        for layer, assignment, adapter in zip(
            model.model.layers, assignments, adapters or [None] * len(assignments), strict=True
        )
    ]
    samples = calibration_samples(config=config, held_out=True)
    try:
        logit_error = _logit_error(model=model, layers=layers, samples=samples)
    finally:
        for layer in layers:
            layer.remove()
    title = "Tuned router error" if adapters else "Perfect router error"
    if adapters and not correction:
        title = "Router-only error"
    columns = ["error", "topk_recall", "score_recall"] if adapters else ["error"]
    table = Table("Layer", f"k={config.active_experts}", *columns[1:], title=title)
    layer_metrics = [layer.metrics() for layer in layers]
    rows = [[metrics[column] for column in columns] for metrics in layer_metrics]
    for index, row in enumerate(rows):
        table.add_row(str(index), *(f"{value:.1%}" for value in row))
    table.add_section()
    table.add_row("mean", *(f"{value:.1%}" for value in torch.tensor(rows).mean(dim=0)))
    table.add_section()
    table.add_row("KL", f"{logit_error['kl']:.3f}")
    table.add_row("same top", f"{logit_error['same']:.1%}")
    Console().print(table)
    tokens: dict[str, int] = {}
    for task, sample in samples:
        tokens[task] = tokens.get(task, 0) + len(sample)
    return {"tokens": tokens, "layers": layer_metrics, "logit_error": logit_error}


def _logit_error(
    *, model: PreTrainedModel, layers: list["_LayerError"], samples: list[tuple[str, list[int]]]
) -> dict[str, float]:
    """Return the mean KL from dense and the share of the same top token."""
    divergence = same = 0.0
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
                dense += [
                    part.float().log_softmax(-1).topk(TOP_TOKENS) for part in logits.split(PART)
                ]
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
                divergence += kl(log=log, top=top, indices=indices).item()
                same += (log.argmax(-1) == indices[:, 0]).sum().item()
                progress.update(bar, advance=len(part))
    count = sum(len(tokens) for _, tokens in samples)
    return {"kl": divergence / count, "same": same / count}


def _forward(*, model: PreTrainedModel, tokens: list[int]) -> Iterator[torch.Tensor]:
    """Yield the logits of every chunk of the tokens, run through one cache."""
    cache = DynamicCache(config=model.config)
    for offset in range(0, len(tokens), CHUNK):
        chunk = torch.tensor([tokens[offset : offset + CHUNK]], device=model.device)
        yield model(input_ids=chunk, past_key_values=cache).logits[0]


def kl(*, log: torch.Tensor, top: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """Return the summed KL from dense over its top tokens and the rest of the vocabulary."""
    chosen = log.gather(-1, indices)
    dense, moe = (
        torch.cat([values, (1 - values.exp().sum(-1, keepdim=True)).clamp_min(1e-12).log()], -1)
        for values in (top, chosen)
    )
    return torch.nn.functional.kl_div(moe, dense, reduction="sum", log_target=True)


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
        correction: bool = True,
    ) -> None:
        super().__init__(
            mlp=mlp, assignment=assignment, config=config, adapter=adapter if correction else None
        )
        device = self._down_proj.weight.device
        # Reloading with device_map="auto" can place the layer on a different GPU.
        self._router = adapter.to(device).router if adapter else None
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
        activations = inputs[0][0]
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
            "error": (self._error / self._norm.clamp_min(1e-8)).sqrt().item(),
            "expert_usage": self._usage.tolist(),
        }
        if self._router:
            result["topk_recall"] = (self._overlap / self._usage.sum()).item()
            result["score_recall"] = (self._captured / self._best.clamp_min(1e-8)).item()
        return result
