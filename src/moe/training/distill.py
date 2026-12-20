import json
import sys
from functools import partial
from pathlib import Path
from typing import cast

import torch
from rich.console import Console
from rich.progress import Progress
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel

from moe.error import PART, dense_top, evaluate, kl
from moe.shared import Adapter, MoeLayer, calibration_samples, route
from shared import MoeConfig
from utils import SEED
from utils.log import logger

WINDOW = 2048  # supervised positions per step, excluding the context prefix
LEARNING_RATE = 1e-4
MAX_GRAD_NORM = 1.0

type DenseTop = list[tuple[torch.Tensor, torch.Tensor]]


class _DistillLayer(MoeLayer):
    """Replaces the dense MLP output with the shared and routed experts' and the correction."""

    def __init__(
        self,
        *,
        layer: torch.nn.Module,
        assignment: torch.Tensor,
        config: MoeConfig,
        adapter: Adapter,
    ) -> None:
        mlp = cast("torch.nn.Module", layer.mlp)
        super().__init__(mlp=mlp, assignment=assignment, config=config, adapter=adapter)
        self._router = adapter.to(self._down_proj.weight.device).router
        self._hooks.append(self._down_proj.register_forward_hook(self._route))

    def _route(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor:
        _, weights = route(scores=self._router(self._inputs.float()), active=self._active)
        moe = self.moe(down_proj=down_proj, activations=inputs[0][0], weights=weights)
        self._clear_stashed()
        return moe.to(output.dtype)[None]


def routed_layers(
    *,
    model: PreTrainedModel,
    assignments: list[torch.Tensor],
    adapters: list[Adapter],
    config: MoeConfig,
) -> list[_DistillLayer]:
    return [
        _DistillLayer(layer=layer, assignment=assignment, config=config, adapter=adapter)
        for layer, assignment, adapter in zip(
            model.model.layers, assignments, adapters, strict=True
        )
    ]


def distill(  # noqa: PLR0913
    *,
    model: PreTrainedModel,
    assignments: list[torch.Tensor],
    adapters: list[Adapter],
    samples: list[tuple[str, list[int]]],
    config: MoeConfig,
    checkpoint_path: Path,
) -> None:
    """Jointly tune the corrections and selected router weights on overlapping windows."""
    windows = [
        (
            tokens[max(0, offset - config.distill_prefix) : offset + WINDOW],
            min(offset, config.distill_prefix),
        )
        for _, tokens in samples
        for offset in range(0, len(tokens), WINDOW)
    ]
    validate = partial(
        evaluate,
        model=model,
        assignments=assignments,
        config=config,
        adapters=adapters,
        samples=calibration_samples(config=config, split="validation"),
    )
    best = validate()
    history = [best]
    best_epoch = 0
    dense = _dense_top(model=model, windows=windows)
    trained, copies, schedule = _optimizer(
        adapters=adapters, steps=config.distill_epochs * len(windows)
    )
    torch.save(copies, checkpoint_path)
    for p in trained:
        p.requires_grad_()
    total = sum(len(tokens) - prefix for tokens, prefix in windows)
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    for epoch in range(1, config.distill_epochs + 1):
        layers = routed_layers(
            model=model, assignments=assignments, adapters=adapters, config=config
        )
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        try:
            with progress:
                bar = progress.add_task(f"distilling epoch {epoch}", total=total)
                divergence = 0.0
                generator = torch.Generator().manual_seed(SEED + epoch)
                for index in torch.randperm(len(windows), generator=generator).tolist():
                    tokens, prefix = windows[index]
                    window = torch.tensor([tokens], device=model.device)
                    hidden = model.model(input_ids=window, use_cache=False).last_hidden_state[
                        0, prefix:
                    ]
                    # Recompute vocabulary logits per part in the backward pass.
                    loss, batch_kl = sum(
                        checkpoint(
                            _loss,
                            lm_head=model.lm_head,
                            hidden=part,
                            top=top.to(model.device),
                            indices=indices.to(model.device),
                            config=config,
                            use_reentrant=False,
                        )
                        for part, (top, indices) in zip(
                            hidden.split(PART), dense[index], strict=True
                        )
                    ).unbind()
                    (loss / len(hidden)).backward()
                    _step(trained=trained, copies=copies, schedule=schedule)
                    divergence += batch_kl.item()
                    progress.update(bar, advance=len(hidden))
        finally:
            for layer in layers:
                layer.remove()
            model.gradient_checkpointing_disable()
            model.disable_input_require_grads()  # Remove the embedding hook before reuse.
            model.eval()
        metrics = validate()
        history.append(metrics)
        logger.info(
            "distill epoch %d/%d: train KL %.3f, validation KL %.3f, same top %.2f%%",
            epoch,
            config.distill_epochs,
            divergence / total,
            metrics["kl"],
            metrics["same"] * 100,
        )
        if (metrics["same"], -metrics["kl"]) > (best["same"], -best["kl"]):
            best, best_epoch = metrics, epoch
            torch.save(copies, checkpoint_path)
        (config.log / "validation.json").write_text(
            json.dumps({"best_epoch": best_epoch, "epochs": history}, indent=2)
        )
        if epoch - best_epoch >= config.distill_patience:
            break
    logger.info(
        "restoring distillation epoch %d, validation same top %.2f%%",
        best_epoch,
        best["same"] * 100,
    )
    with torch.no_grad():
        for p, saved in zip(
            trained,
            torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=True),
            strict=True,
        ):
            p.requires_grad_(requires_grad=False).copy_(saved)
    checkpoint_path.unlink()


def _dense_top(*, model: PreTrainedModel, windows: list[tuple[list[int], int]]) -> list[DenseTop]:
    """Cache only the teacher targets after the context prefix."""
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    bar = progress.add_task("dense logits", total=sum(len(tokens) for tokens, _ in windows))
    dense = []
    with torch.no_grad(), progress:
        for tokens, prefix in windows:
            input_ids = torch.tensor([tokens], device=model.device)
            hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[0, prefix:]
            dense.append(
                [
                    (top.cpu(), indices.cpu())
                    for top, indices in (
                        dense_top(logits=model.lm_head(part)) for part in hidden.split(PART)
                    )
                ]
            )
            progress.update(bar, advance=len(tokens))
    return dense


def _loss(
    *,
    lm_head: torch.nn.Module,
    hidden: torch.Tensor,
    top: torch.Tensor,
    indices: torch.Tensor,
    config: MoeConfig,
) -> torch.Tensor:
    """Keep KL comparable across experiments while training on the teacher's ranking too."""
    log = lm_head(hidden).float().log_softmax(-1)
    divergence = kl(log=log, top=top, indices=indices).sum()
    winner = indices[:, 0]
    loss = divergence + config.top1_weight * torch.nn.functional.nll_loss(
        log, winner, reduction="sum"
    )
    if config.margin_weight:
        values, ids = log.topk(2)
        competitor = torch.where(ids[:, 0] == winner, values[:, 1], values[:, 0])
        score = log.gather(1, indices[:, :1]).squeeze(1)
        loss = loss + config.margin_weight * (0.1 + competitor - score).relu().sum()
    return torch.stack((loss, divergence.detach()))


def _optimizer(
    *, adapters: list[Adapter], steps: int
) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.optim.lr_scheduler.LinearLR]:
    corrections = [p for adapter in adapters for p in adapter.correction_parameters()]
    routers = [adapter.router.weight for adapter in adapters]
    trained = corrections + routers
    # Keep Adam moments off the H100. The model and gradients already fill most of it.
    copies = [p.detach().cpu().pin_memory() if p.is_cuda else p.detach().clone() for p in trained]
    optimizer = torch.optim.AdamW(
        [
            {"params": copies[: len(corrections)], "lr": LEARNING_RATE},
            {"params": copies[len(corrections) :], "lr": LEARNING_RATE / 10},
        ],
        weight_decay=0.0,
        fused=True,
    )
    schedule = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.0,
        total_iters=steps,
    )
    return trained, copies, schedule


@torch.no_grad()
def _step(
    *,
    trained: list[torch.Tensor],
    copies: list[torch.Tensor],
    schedule: torch.optim.lr_scheduler.LinearLR,
) -> None:
    torch.nn.utils.clip_grad_norm_(trained, MAX_GRAD_NORM)
    for p, copy in zip(trained, copies, strict=True):
        copy.grad = p.grad.cpu()
        p.grad = None
    schedule.optimizer.step()
    schedule.optimizer.zero_grad()
    schedule.step()
    for p, copy in zip(trained, copies, strict=True):
        p.copy_(copy, non_blocking=True)
