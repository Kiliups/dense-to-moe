from typing import Any

import torch
from rich.console import Console
from rich.table import Table

from moe.replay import feed, load_model
from shared import MoeConfig

STEPS = 3  # powers of two compared below and above config.active_experts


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
    tokens = feed(model=model, config=config, layers=layers)
    table = Table(
        "Layer", *(f"k={k}" for k in active_steps(config=config)), title="Perfect router error"
    )
    errors = [layer.error(task=None) for layer in layers]
    for index, layer_errors in enumerate(errors):
        table.add_row(str(index), *(f"{error:.4f}" for error in layer_errors))
    table.add_section()
    table.add_row("mean", *(f"{error:.4f}" for error in torch.tensor(errors).mean(dim=0)))
    Console().print(table)
    return {"tokens": tokens, "layers": [layer.metrics() for layer in layers]}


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
        down_proj.register_forward_hook(self._measure)

    def _measure(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        activations = inputs[0][0]
        dense = output[0].float()
        contributions = activations.float().abs() * self._weight_norms
        scores = contributions.new_zeros(len(contributions), len(self._usage) + 1)
        scores.index_add_(1, self._experts, contributions)
        self._shared_contribution += scores[:, -1].sum().item()
        self._contribution += scores.sum().item()
        # The perfect router picks the experts that contribute the most to this token.
        ranking = scores[:, :-1].argsort(dim=1, descending=True)
        chosen = ranking[:, : self._active].flatten()
        self._usage += chosen.bincount(minlength=len(self._usage)).cpu()
        errors = self._errors.setdefault(self.task, torch.zeros(len(self._steps)))
        for index, active in enumerate(self._steps):
            keep = torch.zeros_like(scores, dtype=torch.bool)
            keep[:, -1] = True
            keep.scatter_(1, ranking[:, :active], value=True)
            moe = down_proj.forward(activations * keep[:, self._experts]).float()
            errors[index] += (dense - moe).square().sum().item()
        self._norms[self.task] = self._norms.get(self.task, 0.0) + dense.square().sum().item()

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
