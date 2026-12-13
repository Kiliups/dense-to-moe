import sys
from typing import Any

import torch
from rich.console import Console
from rich.progress import Progress
from rich.table import Table
from transformers import DynamicCache, PreTrainedModel

from moe.shared import (
    CHUNK,
    Adapter,
    MoeLayer,
    active_steps,
    calibration_samples,
    load_model,
)
from shared import MoeConfig

# Fewer for the logit error, each of which costs a full forward pass over the tokens.
LOSS_STEPS = 1


def log_router_error(
    *,
    assignments: list[torch.Tensor],
    config: MoeConfig,
    adapters: list[Adapter] | None = None,
    correction: bool = True,
) -> dict[str, Any]:
    """Log per layer the error on the held out tokens of shared + routed experts chosen by a
    perfect router, or by the tuned adapters (with or without the low-rank correction)."""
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
    try:
        tokens, logit_error = _logit_error(model=model, layers=layers, config=config)
    finally:
        for layer in layers:
            layer.remove()
    title = "Tuned router error" if adapters else "Perfect router error"
    if adapters and not correction:
        title = "Router-only error"
    table = Table("Layer", *(f"k={k}" for k in active_steps(config=config)), title=title)
    layer_metrics = [layer.metrics() for layer in layers]
    if adapters:
        table.add_column(f"recall@{config.active_experts}")
        errors = [[*metrics["error"], metrics["topk_recall"]] for metrics in layer_metrics]
    else:
        errors = [metrics["error"] for metrics in layer_metrics]
    for index, layer_errors in enumerate(errors):
        table.add_row(str(index), *(f"{error:.1%}" for error in layer_errors))
    table.add_section()
    table.add_row("mean", *(f"{error:.1%}" for error in torch.tensor(errors).mean(dim=0)))
    table.add_section()
    for row, key, form in (("KL", "kl", "{:.3f}"), ("same top", "same", "{:.1%}")):
        table.add_row(
            row,
            *(
                form.format(logit_error[k][key]) if k in logit_error else ""
                for k in active_steps(config=config)
            ),
        )
    Console().print(table)
    return {"tokens": tokens, "layers": layer_metrics, "logit_error": logit_error}


def _logit_error(
    *, model: PreTrainedModel, layers: list["_LayerError"], config: MoeConfig
) -> tuple[dict[str, int], dict[int, dict[str, float]]]:
    """Return the tokens per task and per number of active experts the mean KL divergence from
    dense and the share of the same top token."""
    # The dense pass (None) also measures the layer errors.
    actives = [None, *active_steps(config=config, powers=LOSS_STEPS)]
    divergence, same = [0.0] * len(actives), [0.0] * len(actives)
    tokens_per_task: dict[str, int] = {}
    samples = calibration_samples(config=config, held_out=True)
    # The progress bar goes to the terminal only, not into console.log.
    progress = Progress(console=Console(file=sys.__stderr__), transient=True)
    bar = progress.add_task("router error", total=sum(len(tokens) for _, tokens in samples))
    with torch.inference_mode(), progress:
        for task, tokens in samples:
            # On the CPU, since one per active count of a long sample does not fit beside the model.
            caches = [DynamicCache(config=model.config, offloading=True) for _ in actives]
            for offset in range(0, len(tokens), CHUNK):
                chunk = torch.tensor([tokens[offset : offset + CHUNK]], device=model.device)
                for index, (active, cache) in enumerate(zip(actives, caches, strict=True)):
                    for layer in layers:
                        layer.task, layer.route = task, active
                    logits = model(input_ids=chunk, past_key_values=cache).logits[0]
                    if active is None:
                        dense = logits
                        continue
                    # In parts, so the float logits fit in memory.
                    for dense_part, part in zip(dense.split(512), logits.split(512), strict=True):
                        dense_log, log = (
                            dense_part.float().log_softmax(-1),
                            part.float().log_softmax(-1),
                        )
                        divergence[index] += torch.nn.functional.kl_div(
                            log, dense_log, reduction="sum", log_target=True
                        ).item()
                        same[index] += (dense_log.argmax(-1) == log.argmax(-1)).sum().item()
                progress.update(bar, description=f"router error {task}", advance=chunk.shape[1])
            tokens_per_task[task] = tokens_per_task.get(task, 0) + len(tokens)
    count = sum(tokens_per_task.values())
    return tokens_per_task, {
        active: {"kl": kl / count, "same": top / count}
        for active, kl, top in zip(actives[1:], divergence[1:], same[1:], strict=True)
    }


class _LayerError(MoeLayer):
    """Compares the dense MLP output with shared + the top routed experts of every token."""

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
        # Reloading with device_map="auto" can place the layer on a different GPU.
        self._router = adapter.to(self._down_proj.weight.device).router if adapter else None
        self._steps = active_steps(config=config)
        self._errors: dict[str, torch.Tensor] = {}
        self._norms: dict[str, float] = {}
        self._shared_contribution = 0.0
        self._contribution = 0.0
        self._overlap = self._chosen_score = self._perfect_score = 0.0
        self._usage = torch.zeros(config.experts, dtype=torch.int64)
        self.task = ""
        # The experts per token that replace the dense output, None measures the error instead.
        self.route: int | None = None
        self._hooks.append(self._down_proj.register_forward_hook(self._measure))

    def _measure(  # noqa: PLR0917
        self, down_proj: torch.nn.Module, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> torch.Tensor | None:
        activations = inputs[0][0]
        logits = self._router(self._inputs.float()) if self._router else None
        if self.route:
            if logits is None:
                logits = self.scores(activations=activations)[:, :-1]
            moe = self.moe(
                down_proj=down_proj,
                activations=activations,
                chosen=logits.topk(self.route).indices,
            )
            self._clear_stashed()
            return moe.to(output.dtype)[None]
        dense = output[0].float()
        scores = self.scores(activations=activations)
        if logits is None:
            logits = scores[:, :-1]
        self._shared_contribution += scores[:, -1].sum().item()
        self._contribution += scores.sum().item()
        chosen = logits.topk(self._active).indices
        self._usage += chosen.flatten().bincount(minlength=len(self._usage)).cpu()
        if self._router:
            values, perfect = scores[:, :-1].topk(self._active)
            self._overlap += (chosen[:, :, None] == perfect[:, None, :]).sum().item()
            self._chosen_score += scores.gather(1, chosen).sum().item()
            self._perfect_score += values.sum().item()
        errors = self._errors.setdefault(self.task, torch.zeros(len(self._steps)))
        for index, active in enumerate(self._steps):
            moe = self.moe(
                down_proj=down_proj,
                activations=activations,
                chosen=logits.topk(active).indices,
            )
            errors[index] += (dense - moe).square().sum().item()
        self._norms[self.task] = self._norms.get(self.task, 0.0) + dense.square().sum().item()
        self._clear_stashed()
        return None

    def error(self, *, task: str | None) -> list[float]:
        """Return the relative error per number of active experts, of one task or all tasks."""
        tasks = [task] if task else list(self._errors)
        errors = torch.stack([self._errors[name] for name in tasks]).sum(dim=0)
        norm = sum(self._norms[name] for name in tasks)
        return (errors / max(norm, 1e-8)).sqrt().tolist()

    def metrics(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "error": self.error(task=None),
            "task_error": {task: self.error(task=task) for task in self._errors},
            "shared_share": self._shared_contribution / max(self._contribution, 1e-8),
            "expert_usage": self._usage.tolist(),
        }
        if self._router:
            result["topk_recall"] = self._overlap / self._usage.sum().item()
            result["score_recall"] = self._chosen_score / max(self._perfect_score, 1e-8)
        return result
