import json
import os
from dataclasses import asdict
from typing import Any

import torch

from moe.error import active_steps
from moe.replay import Graph
from shared import MoeConfig


def save_experts(*, assignments: list[torch.Tensor], config: MoeConfig) -> None:
    """Save the expert of every neuron per layer, -1 for shared."""
    torch.save(torch.stack(assignments).short(), config.log / "experts.pt")


def save_metrics(
    *,
    graphs: list[Graph],
    assignments: list[torch.Tensor],
    router_error: dict[str, Any],
    config: MoeConfig,
) -> None:
    """Save the run's commit, config and per layer metrics to compare runs later."""
    layers = [
        {**metrics, **_correlation(correlation=graph.correlation, assignment=assignment)}
        for graph, assignment, metrics in zip(
            graphs, assignments, router_error["layers"], strict=True
        )
    ]
    metrics = {
        "commit": os.environ["COMMIT"],
        "config": asdict(config),
        "active_experts": active_steps(config=config),
        "tokens": router_error["tokens"],
        "layers": layers,
    }
    (config.log / "moe.json").write_text(json.dumps(metrics, indent=2, default=str))


def _correlation(*, correlation: torch.Tensor, assignment: torch.Tensor) -> dict[str, float]:
    """Return the mean correlation between neurons of the same and of different experts."""
    labels = assignment[assignment >= 0]
    different = labels[:, None] != labels
    same = ~different
    same.fill_diagonal_(fill_value=False)
    return {
        "correlation_inside": correlation[same].mean().item(),
        "correlation_across": correlation[different].mean().item(),
    }
