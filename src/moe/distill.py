import json
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from transformers import PreTrainedModel

from moe.evaluate import PART, Evaluator, Metrics, dense_top, kl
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
    optimizer = _AdamW(
        adapters=adapters,
        steps=config.distill_epochs * len(windows),
        max_tokens=max(len(window.tokens) for window in windows),
    )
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
                "distill epoch %d/%d: train KL %.3f, validation KL %.3f, same top %.2f%%, "
                "assistant same top %.2f%%",
                epoch,
                config.distill_epochs,
                train_kl,
                metrics["kl"],
                metrics["same"] * 100,
                metrics["assistant"]["same"] * 100,
            )
            if _quality(metrics=metrics) > _quality(metrics=best):
                best, best_epoch = metrics, epoch
                optimizer.save(path=best_path)
            (config.log / "validation.json").write_text(
                json.dumps({"best_epoch": best_epoch, "epochs": history}, indent=2)
            )
            if epoch - best_epoch >= config.distill_patience:
                break
        logger.info(
            "restoring distillation epoch %d, validation assistant same top %.2f%%",
            best_epoch,
            best["assistant"]["same"] * 100,
        )
        optimizer.load(path=best_path)
        best_path.unlink()


def _quality(*, metrics: Metrics) -> tuple[float, float]:
    return metrics["assistant"]["same"], -metrics["assistant"]["kl"]


def _windows(*, model: PreTrainedModel, samples: list[Sample], prefix: int) -> list[_Window]:
    spans = [
        (tokens[offset - min(offset, prefix) : offset + WINDOW], min(offset, prefix))
        for _, tokens, _ in samples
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
            teacher = [dense_top(logits=model.lm_head(part)) for part in hidden.split(PART)]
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
    optimizer: "_AdamW",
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
            # The head is frozen. Keep only its input gradients between vocabulary chunks.
            gradients = []
            window_kl = hidden.new_zeros((), dtype=torch.float32)
            for part, (top, indices) in zip(hidden.split(PART), window.teacher, strict=True):
                inputs = part.detach().requires_grad_()
                loss, divergence_part = _loss(
                    lm_head=model.lm_head,
                    hidden=inputs,
                    top=top.to(model.device),
                    indices=indices.to(model.device),
                    config=config,
                )
                (gradient,) = torch.autograd.grad(loss / len(hidden), inputs)
                gradients.append(gradient)
                window_kl += divergence_part
            hidden.backward(torch.cat(gradients))
            optimizer.step()
            divergence += window_kl.item()
            progress.update(bar, advance=len(hidden))
    return divergence / total


def _loss(
    *,
    lm_head: torch.nn.Module,
    hidden: torch.Tensor,
    top: torch.Tensor,
    indices: torch.Tensor,
    config: MoeConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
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
    return loss, divergence.detach()


class _AdamW:
    def __init__(self, *, adapters: list[Adapter], steps: int, max_tokens: int) -> None:
        corrections = [p for adapter in adapters for p in adapter.correction_parameters()]
        routers = [adapter.router.weight for adapter in adapters]
        self.trained = [p.requires_grad_() for p in corrections + routers]
        self.nbytes = sum(p.nbytes for p in self.trained)
        self.devices = {p.device for p in self.trained}
        # Budget gradients and both FP32 moments, plus headroom for checkpointed activations.
        device = self.trained[0].device
        required = 3 * self.nbytes + 20 * 2**30 * max_tokens // (2 * WINDOW)
        self.offload = True
        if device.type == "cuda" and len(self.devices) == 1:
            torch.cuda.empty_cache()
            self.offload = torch.cuda.mem_get_info(device)[0] < required
        self.weights = self.trained
        if self.offload:
            self.weights = [
                p.detach().cpu().pin_memory() if p.is_cuda else p.detach().clone()
                for p in self.trained
            ]
            for p, copy in zip(self.trained, self.weights, strict=True):
                copy.grad = torch.empty_like(copy, pin_memory=p.is_cuda)
        logger.info("distillation AdamW on %s", "cpu" if self.offload else device)
        optimizer = torch.optim.AdamW(
            [
                {"params": self.weights[: len(corrections)], "lr": LEARNING_RATE},
                {"params": self.weights[len(corrections) :], "lr": LEARNING_RATE / 10},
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
        optimizer = self.schedule.optimizer
        if self.offload:
            for parameter, copy in zip(self.trained, self.weights, strict=True):
                copy.grad.copy_(parameter.grad, non_blocking=True)
                parameter.grad = None
            for device in self.devices:
                if device.type == "cuda":
                    torch.cuda.current_stream(device).synchronize()
        optimizer.step()
        self.schedule.step()
        if self.offload:
            for parameter, copy in zip(self.trained, self.weights, strict=True):
                parameter.copy_(copy, non_blocking=True)
        else:
            optimizer.zero_grad()

    def save(self, *, path: Path) -> None:
        torch.save(self.weights, path)

    @torch.no_grad()
    def load(self, *, path: Path) -> None:
        saved = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        for parameter, copy in zip(self.trained, saved, strict=True):
            parameter.requires_grad_(requires_grad=False).copy_(copy)
