import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel

from moe.evaluate import PART, Evaluator, dense_top, kl
from moe.layer import Adapter, Moe
from moe.samples import Sample, Samples
from moe.storage import scratch_dir
from shared import MoeConfig
from utils import SEED
from utils.log import logger, terminal_progress

WINDOW = 2048
LEARNING_RATE = 1e-4
MAX_GRAD_NORM = 1.0


@dataclass(frozen=True)
class _Window:
    tokens: list[int]
    prefix: int
    teacher: list[tuple[torch.Tensor, torch.Tensor]]


def distill(*, moe: Moe, adapters: list[Adapter], samples: Samples, evaluator: Evaluator) -> None:
    config = moe.config
    validate = partial(evaluator.logit_error, adapters=adapters, samples=samples.validation)
    best, best_epoch = validate(), 0
    history = [best]
    windows = _windows(model=moe.model, samples=samples.train, prefix=config.distill_prefix)
    optimizer = _OffloadedAdamW(adapters=adapters, steps=config.distill_epochs * len(windows))
    with scratch_dir(config=config, fallback=config.data, required=optimizer.nbytes) as scratch:
        best_path = scratch / "best_distillation.pt"
        optimizer.save(path=best_path)
        for epoch in range(1, config.distill_epochs + 1):
            with moe.routed(adapters=adapters), _training(model=moe.model):
                train_kl = _train_epoch(
                    model=moe.model,
                    windows=windows,
                    optimizer=optimizer,
                    config=config,
                    epoch=epoch,
                )
            metrics = validate()
            history.append(metrics)
            logger.info(
                "distill epoch %d/%d: train KL %.3f, validation KL %.3f, same top %.2f%%",
                epoch,
                config.distill_epochs,
                train_kl,
                metrics["kl"],
                metrics["same"] * 100,
            )
            if (metrics["same"], -metrics["kl"]) > (best["same"], -best["kl"]):
                best, best_epoch = metrics, epoch
                optimizer.save(path=best_path)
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
        optimizer.load(path=best_path)
        best_path.unlink()


def _logits(*, model: PreTrainedModel, hidden: torch.Tensor) -> torch.Tensor:
    logits = model.lm_head(hidden)
    if model.config.model_type == "muse_glimmer":
        text = model.config.text_config
        cap = text.final_logit_softcapping
        logits = torch.tanh(logits * text.output_multiplier / cap) * cap
    return logits


def _windows(*, model: PreTrainedModel, samples: list[Sample], prefix: int) -> list[_Window]:
    spans = [
        (tokens[offset - min(offset, prefix) : offset + WINDOW], min(offset, prefix))
        for _, tokens in samples
        for offset in range(0, len(tokens), WINDOW)
    ]
    windows = []
    with torch.no_grad(), terminal_progress() as progress:
        bar = progress.add_task("dense logits", total=sum(len(tokens) for tokens, _ in spans))
        for tokens, context in spans:
            input_ids = torch.tensor([tokens], device=model.device)
            hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[
                0, context:
            ]
            teacher = [
                dense_top(logits=_logits(model=model, hidden=part)) for part in hidden.split(PART)
            ]
            teacher = [(top.cpu(), indices.cpu()) for top, indices in teacher]
            windows.append(_Window(tokens=tokens, prefix=context, teacher=teacher))
            progress.update(bar, advance=len(tokens))
    return windows


@contextmanager
def _training(*, model: PreTrainedModel) -> Iterator[None]:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    try:
        yield
    finally:
        model.gradient_checkpointing_disable()
        model.disable_input_require_grads()
        model.eval()


def _train_epoch(
    *,
    model: PreTrainedModel,
    windows: list[_Window],
    optimizer: "_OffloadedAdamW",
    config: MoeConfig,
    epoch: int,
) -> float:
    total = sum(len(window.tokens) - window.prefix for window in windows)
    order = torch.randperm(len(windows), generator=torch.Generator().manual_seed(SEED + epoch))
    divergence = 0.0
    with terminal_progress() as progress:
        bar = progress.add_task(f"distilling epoch {epoch}", total=total)
        for window in (windows[index] for index in order.tolist()):
            input_ids = torch.tensor([window.tokens], device=model.device)
            hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            hidden = hidden[0, window.prefix :]
            loss, window_kl = sum(
                checkpoint(
                    _loss,
                    model=model,
                    hidden=part,
                    top=top.to(model.device),
                    indices=indices.to(model.device),
                    config=config,
                    use_reentrant=False,
                )
                for part, (top, indices) in zip(hidden.split(PART), window.teacher, strict=True)
            ).unbind()
            (loss / len(hidden)).backward()
            optimizer.step()
            divergence += window_kl.item()
            progress.update(bar, advance=len(hidden))
    return divergence / total


def _loss(
    *,
    model: PreTrainedModel,
    hidden: torch.Tensor,
    top: torch.Tensor,
    indices: torch.Tensor,
    config: MoeConfig,
) -> torch.Tensor:
    log = _logits(model=model, hidden=hidden).float().log_softmax(-1)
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


class _OffloadedAdamW:
    def __init__(self, *, adapters: list[Adapter], steps: int) -> None:
        corrections = [p for adapter in adapters for p in adapter.correction_parameters()]
        routers = [adapter.router.weight for adapter in adapters]
        self.trained = [p.requires_grad_() for p in corrections + routers]
        self.copies = [
            p.detach().cpu().pin_memory() if p.is_cuda else p.detach().clone() for p in self.trained
        ]
        self.nbytes = sum(copy.nbytes for copy in self.copies)
        optimizer = torch.optim.AdamW(
            [
                {"params": self.copies[: len(corrections)], "lr": LEARNING_RATE},
                {"params": self.copies[len(corrections) :], "lr": LEARNING_RATE / 10},
            ],
            weight_decay=0.0,
            fused=True,
        )
        self.schedule = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.0, total_iters=steps
        )

    @torch.no_grad()
    def step(self) -> None:
        torch.nn.utils.clip_grad_norm_(self.trained, MAX_GRAD_NORM)
        for parameter, copy in zip(self.trained, self.copies, strict=True):
            copy.grad = parameter.grad.cpu()
            parameter.grad = None
        self.schedule.optimizer.step()
        self.schedule.optimizer.zero_grad()
        self.schedule.step()
        for parameter, copy in zip(self.trained, self.copies, strict=True):
            parameter.copy_(copy, non_blocking=True)

    def save(self, *, path: Path) -> None:
        torch.save(self.copies, path)

    @torch.no_grad()
    def load(self, *, path: Path) -> None:
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        for parameter, copy in zip(self.trained, saved, strict=True):
            parameter.requires_grad_(requires_grad=False).copy_(copy)
