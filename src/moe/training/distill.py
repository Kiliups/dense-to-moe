import sys
from typing import cast

import torch
from rich.console import Console
from rich.progress import Progress
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel

from moe.error import PART, TOP_TOKENS, kl
from moe.shared import Adapter, MoeLayer, route
from shared import MoeConfig
from utils import SEED
from utils.log import logger

WINDOW = 2048  # tokens per step, each without the ones before, since checkpointing has no cache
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
        with torch.no_grad():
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


def distill(
    *,
    model: PreTrainedModel,
    assignments: list[torch.Tensor],
    adapters: list[Adapter],
    samples: list[tuple[str, list[int]]],
    config: MoeConfig,
) -> None:
    """Train every correction end to end on the KL of the MoE's logits from the dense model's,
    over its top tokens as in the router error, with the routers fixed."""
    windows = [
        tokens[offset : offset + WINDOW]
        for _, tokens in samples
        for offset in range(0, len(tokens), WINDOW)
    ]
    dense = _dense_top(model=model, windows=windows)
    layers = routed_layers(model=model, assignments=assignments, adapters=adapters, config=config)
    trained = [p.requires_grad_() for adapter in adapters for p in adapter.correction_parameters()]
    # The optimizer steps copies on the CPU, since its moments don't fit on an H100 beside the
    # model. Fused, since the default foreach copies every parameter at once.
    copies = [p.detach().cpu().pin_memory() for p in trained]
    optimizer = torch.optim.AdamW(copies, lr=LEARNING_RATE, weight_decay=0.0, fused=True)
    schedule = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1.0,
        end_factor=0.0,
        total_iters=config.distill_epochs * len(windows),
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    total = sum(len(window) for window in windows)
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    try:
        with progress:
            for epoch in range(1, config.distill_epochs + 1):
                bar = progress.add_task(f"distilling epoch {epoch}", total=total)
                divergence = 0.0
                generator = torch.Generator().manual_seed(SEED + epoch)
                for index in torch.randperm(len(windows), generator=generator).tolist():
                    window = torch.tensor([windows[index]], device=model.device)
                    hidden = model.model(input_ids=window, use_cache=False).last_hidden_state[0]
                    # Per part, recomputed in the backward pass, so the vocabulary's logits of
                    # only one part are in memory.
                    loss = sum(
                        checkpoint(
                            _kl,
                            lm_head=model.lm_head,
                            hidden=part,
                            top=top.to(model.device),
                            indices=indices.to(model.device),
                            use_reentrant=False,
                        )
                        for part, (top, indices) in zip(
                            hidden.split(PART), dense[index], strict=True
                        )
                    )
                    (loss / window.numel()).backward()
                    torch.nn.utils.clip_grad_norm_(trained, MAX_GRAD_NORM)
                    for p, copy in zip(trained, copies, strict=True):
                        copy.grad = p.grad.cpu()
                        p.grad = None
                    optimizer.step()
                    optimizer.zero_grad()
                    schedule.step()
                    for p, copy in zip(trained, copies, strict=True):
                        p.detach().copy_(copy)
                    divergence += loss.item()
                    progress.update(bar, advance=window.numel())
                logger.info(
                    f"distill epoch {epoch}/{config.distill_epochs}: KL {divergence / total:.3f}"
                )
    finally:
        for layer in layers:
            layer.remove()
        model.gradient_checkpointing_disable()
        model.eval()
        for p in trained:
            p.requires_grad_(requires_grad=False)


def _dense_top(*, model: PreTrainedModel, windows: list[list[int]]) -> list[DenseTop]:
    """Return per window and part the dense top log probabilities and their tokens, on the CPU,
    once for every epoch."""
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    bar = progress.add_task("dense logits", total=sum(len(window) for window in windows))
    dense = []
    with torch.no_grad(), progress:
        for window in windows:
            input_ids = torch.tensor([window], device=model.device)
            hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state[0]
            parts = (model.lm_head(part).float().log_softmax(-1) for part in hidden.split(PART))
            dense.append(
                [
                    (top.cpu(), indices.cpu())
                    for top, indices in (log.topk(TOP_TOKENS) for log in parts)
                ]
            )
            progress.update(bar, advance=len(window))
    return dense


def _kl(
    *, lm_head: torch.nn.Module, hidden: torch.Tensor, top: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    return kl(log=lm_head(hidden).float().log_softmax(-1), top=top, indices=indices)
