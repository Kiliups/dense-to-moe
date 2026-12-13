import json
import os
import sys
from dataclasses import asdict
from typing import Any

import torch

from moe.shared import Adapter, active_steps
from shared import MoeConfig
from utils.log import logger


def save_experts(*, assignments: list[torch.Tensor], config: MoeConfig) -> None:
    """Save the expert of every neuron per layer, -1 for shared."""
    torch.save(torch.stack(assignments).short(), config.log / "experts.pt")


def load_experts(*, config: MoeConfig) -> list[torch.Tensor]:
    """Load the experts of the latest run of any GPU that saved them."""
    runs = config.log.parents[1].glob("*/*/experts.pt")
    if not (path := max(runs, key=lambda path: path.parent.name, default=None)):
        sys.exit("--resume-experts found no experts")
    logger.info(f"experts: {path}")
    assignments = list(torch.load(path).long())
    for layer in assignments:
        counts = layer[layer >= 0].bincount()
        if len(counts) != config.experts or (counts != config.expert_width).any():
            sys.exit("saved experts do not match experts and expert_width; use --resume")
    return assignments


def save_adapters(*, adapters: list[Adapter], config: MoeConfig) -> None:
    """Save the router and correction per layer, into data since they are large."""
    torch.save([adapter.state_dict() for adapter in adapters], config.data / "adapters.pt")


def save_metrics(
    *,
    router_error: dict[str, Any],
    router_only_error: dict[str, Any],
    tuned_error: dict[str, Any],
    config: MoeConfig,
) -> None:
    """Save the run's commit, config and per layer metrics to compare runs later."""
    metrics = {
        "commit": os.environ["COMMIT"],
        "config": asdict(config),
        "active_experts": active_steps(config=config),
        "tokens": router_error["tokens"],
        "layers": router_error["layers"],
        "logit_error": router_error["logit_error"],
        "router_only": {
            "layers": router_only_error["layers"],
            "logit_error": router_only_error["logit_error"],
        },
        "tuned": {"layers": tuned_error["layers"], "logit_error": tuned_error["logit_error"]},
    }
    (config.log / "moe.json").write_text(json.dumps(metrics, indent=2, default=str))
