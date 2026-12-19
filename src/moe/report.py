import json
import os
import sys
from dataclasses import asdict
from typing import Any

import torch

from moe.shared import Adapter
from shared import MoeConfig
from utils.log import logger


def save_experts(*, assignments: list[torch.Tensor], config: MoeConfig) -> None:
    """Save the expert of every neuron per layer, -1 for shared."""
    torch.save(torch.stack(assignments).short(), config.log / "experts.pt")


def load_experts(*, config: MoeConfig) -> list[torch.Tensor] | None:
    """Load the experts of the latest run of any GPU that saved them."""
    runs = config.log.parents[1].glob("*/*/experts.pt")
    if not (path := max(runs, key=lambda path: path.parent.name, default=None)):
        sys.exit("--resume-experts found no experts")
    # An older split may have used today's validation or test conversations for clustering.
    previous = path.with_name("splits.json")
    if not previous.exists() or previous.read_bytes() != (config.log / "splits.json").read_bytes():
        logger.warning(
            "Saved experts have a different or unknown split or routing mode. Replaying."
        )
        return None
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


def save_metrics(*, errors: dict[str, dict[str, Any]], config: MoeConfig) -> None:
    """Save the run's commit, config and per step and layer metrics to compare runs later."""
    metrics = {
        "commit": os.environ["COMMIT"],
        "config": asdict(config),
        "tokens": errors["perfect router"]["tokens"],
        "steps": {
            step: {"layers": error["layers"], "logit_error": error["logit_error"]}
            for step, error in errors.items()
        },
    }
    (config.log / "moe.json").write_text(json.dumps(metrics, indent=2, default=str))
