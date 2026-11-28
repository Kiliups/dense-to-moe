from typing import Any

import torch
from rich.console import Console
from rich.table import Table
from transformers import DynamicCache, PreTrainedModel

from moe.replay import FORWARD_TOKENS, calibration_samples, load_model
from shared import MoeConfig

STEPS = 3  # powers of two compared below and above config.active_experts
# Tokens the layer and logit errors are measured on, an equal share per task from its first samples.
ERROR_TOKENS = 1_000_000


def active_steps(*, config: MoeConfig) -> list[int]:
    steps = (int(config.active_experts * 2.0**step) for step in range(-STEPS, STEPS + 1))
    return [active for active in steps if 1 <= active <= config.experts]


def log_router_error(*, assignments: list[torch.Tensor], config: MoeConfig) -> dict[str, Any]:
    """Log per layer the error of shared + routed experts chosen by a perfect router."""
    model = load_model(config=config)
    layers = [
        _LayerError(down_proj=layer.mlp.down_proj, assignment=assignment, config=config)
        for layer, assignment in zip(model.model.layers, assignments, strict=True)
    ]
    tokens, logit_error = _logit_error(model=model, layers=layers, config=config)
    table = Table(
        "Layer", *(f"k={k}" for k in active_steps(config=config)), title="Perfect router error"
    )
    errors = [layer.error(task=None) for layer in layers]
    for index, layer_errors in enumerate(errors):
        table.add_row(str(index), *(f"{error:.1%}" for error in layer_errors))
    table.add_section()
    table.add_row("mean", *(f"{error:.1%}" for error in torch.tensor(errors).mean(dim=0)))
    table.add_section()
    table.add_row("loss", *(f"{loss:+.1%}" for loss in logit_error))
    Console().print(table)
    layer_metrics = [layer.metrics() for layer in layers]
    return {"tokens": tokens, "layers": layer_metrics, "logit_error": logit_error}


def _logit_error(
    *, model: PreTrainedModel, layers: list["_LayerError"], config: MoeConfig
) -> tuple[dict[str, int], list[float]]:
    """Return the tokens per task and per number of active experts how much the next token loss
    grows over dense."""
    # The dense pass (None) also measures the layer errors.
    actives = [None, *active_steps(config=config)]
    losses = torch.zeros(len(actives))
    tokens_per_task: dict[str, int] = {}
    for task, tokens in _error_samples(config=config):
        for index, active in enumerate(actives):
            for layer in layers:
                layer.task, layer.route = task, active
            losses[index] += _loss(model=model, tokens=tokens)
        tokens_per_task[task] = tokens_per_task.get(task, 0) + len(tokens)
    return tokens_per_task, (losses[1:] / losses[0] - 1).tolist()


def _error_samples(*, config: MoeConfig) -> list[tuple[str, list[int]]]:
    """Return the first samples of every task, cut to its share of ERROR_TOKENS."""
    samples = list(calibration_samples(config=config))
    tasks = {task for task, _ in samples}
    remaining = dict.fromkeys(tasks, ERROR_TOKENS // len(tasks))
    error_samples = []
    for task, tokens in samples:
        if tokens := tokens[: remaining[task]]:
            error_samples.append((task, tokens))
            remaining[task] -= len(tokens)
    return error_samples


@torch.inference_mode()
def _loss(*, model: PreTrainedModel, tokens: list[int]) -> float:
    """Return the summed next token loss of every token, given the ones before."""
    cache = DynamicCache(config=model.config)
    loss = 0.0
    for offset in range(0, len(tokens) - 1, FORWARD_TOKENS):
        end = min(offset + FORWARD_TOKENS, len(tokens) - 1)
        logits = model(
            input_ids=torch.tensor([tokens[offset:end]], device=model.device),
            past_key_values=cache,
        ).logits[0]
        targets = torch.tensor(tokens[offset + 1 : end + 1], device=model.device)
        loss += torch.nn.functional.cross_entropy(logits.float(), targets, reduction="sum").item()
    return loss


class _LayerError:
    """Compares the dense MLP output with shared + the top routed experts of every token."""

    def __init__(
        self, *, down_proj: torch.nn.Linear, assignment: torch.Tensor, config: MoeConfig
    ) -> None:
        self._weight_norms = down_proj.weight.float().norm(dim=0)
        # The shared neurons (-1) become the last expert, which every token keeps.
        self._experts = (assignment % (config.experts + 1)).to(down_proj.weight.device)
        self._active = config.active_experts
        self._steps = active_steps(config=config)
        self._errors: dict[str, torch.Tensor] = {}
        self._norms: dict[str, float] = {}
        self._shared_contribution = 0.0
        self._contribution = 0.0
        self._usage = torch.zeros(config.experts, dtype=torch.int64)
        self.task = ""
        # The experts per token that replace the dense output, None measures the error instead.
        self.route: int | None = None
        down_proj.register_forward_hook(self._measure)

    def _measure(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor | None:
        activations = inputs[0][0]
        dense = output[0].float()
        contributions = activations.float().abs() * self._weight_norms
        scores = contributions.new_zeros(len(contributions), len(self._usage) + 1)
        scores.index_add_(1, self._experts, contributions)
        # The perfect router picks the experts that contribute the most to this token.
        ranking = scores[:, :-1].argsort(dim=1, descending=True)
        if self.route:
            keep = self._keep(ranking=ranking, active=self.route)
            return down_proj.forward(activations * keep)[None]
        self._shared_contribution += scores[:, -1].sum().item()
        self._contribution += scores.sum().item()
        chosen = ranking[:, : self._active].flatten()
        self._usage += chosen.bincount(minlength=len(self._usage)).cpu()
        errors = self._errors.setdefault(self.task, torch.zeros(len(self._steps)))
        for index, active in enumerate(self._steps):
            moe = down_proj.forward(activations * self._keep(ranking=ranking, active=active))
            errors[index] += (dense - moe.float()).square().sum().item()
        self._norms[self.task] = self._norms.get(self.task, 0.0) + dense.square().sum().item()
        return None

    def _keep(self, *, ranking: torch.Tensor, active: int) -> torch.Tensor:
        """Return per token which neurons the shared and its `active` top ranked experts keep."""
        keep = torch.zeros(
            len(ranking), len(self._usage) + 1, dtype=torch.bool, device=ranking.device
        )
        keep[:, -1] = True
        keep.scatter_(1, ranking[:, :active], value=True)
        return keep[:, self._experts]

    def error(self, *, task: str | None) -> list[float]:
        """Return the relative error per number of active experts, of one task or all tasks."""
        tasks = [task] if task else list(self._errors)
        errors = torch.stack([self._errors[name] for name in tasks]).sum(dim=0)
        norm = sum(self._norms[name] for name in tasks)
        return (errors / norm).sqrt().tolist()

    def metrics(self) -> dict[str, Any]:
        return {
            "error": self.error(task=None),
            "task_error": {task: self.error(task=task) for task in self._errors},
            "shared_share": self._shared_contribution / self._contribution,
            "expert_usage": self._usage.tolist(),
        }
