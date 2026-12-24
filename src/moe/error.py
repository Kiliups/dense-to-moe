from collections.abc import Sequence
from statistics import fmean

import torch
from rich.console import Console
from rich.table import Table
from torch.nn.functional import kl_div, linear, nll_loss
from transformers import PreTrainedModel

from moe.b_replay import CHUNK, replay
from moe.c_clustering import SHARED_EXPERT
from moe.d_router import Router, mlp_activations, routed_layers
from moe.utils import mark_assistant_tokens
from shared import MoeConfig
from utils.log import terminal_progress


class PerfectRouter(torch.nn.Module):
    """Approximate the dense output by greedily selecting experts and revising each pick."""

    def __init__(self, *, mlp: torch.nn.Module, experts: torch.Tensor, config: MoeConfig) -> None:
        super().__init__()
        self.mlp = mlp
        self.experts = experts
        self.shared = experts == SHARED_EXPERT
        self.active_experts = config.active_experts
        routed_neurons = experts.argsort()[self.shared.sum() :]
        self.members = routed_neurons.view(config.experts, config.expert_width)
        self.error = torch.zeros((), device=experts.device)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        projection = self.mlp.down_proj
        activations = mlp_activations(mlp=self.mlp, hidden=hidden)
        dense = projection(activations)
        expert_activations = activations[0][:, self.members]
        expert_weights = projection.weight[:, self.members]
        outputs = torch.einsum("tew,hew->teh", expert_activations, expert_weights).float()
        torch.backends.cuda.matmul.allow_tf32 = True  # TF32 holds the BF16 outputs exactly
        overlaps = outputs @ outputs.mT
        torch.backends.cuda.matmul.allow_tf32 = False
        chosen = self._choose_experts(overlaps=overlaps)
        moe = linear(activations * (chosen[:, self.experts] | self.shared), projection.weight)
        errors = (dense - moe).float().norm(dim=-1) / dense.float().norm(dim=-1)
        self.error += errors.sum()
        return moe

    def _choose_experts(self, *, overlaps: torch.Tensor) -> torch.Tensor:
        # Each gain is the reduction in squared error from adding that expert alone.
        gains = 2 * overlaps.sum(dim=-1) - overlaps.diagonal(dim1=-2, dim2=-1)
        chosen = torch.zeros_like(gains)
        picks = []
        for _ in range(4 * self.active_experts):
            if len(picks) == self.active_experts:
                chosen.scatter_(1, picks.pop(0), 0)
            remaining = gains - 2 * (overlaps @ chosen[:, :, None]).squeeze(-1)
            best = remaining.masked_fill(chosen.bool(), -torch.inf).argmax(dim=-1, keepdim=True)
            chosen.scatter_(1, best, 1)
            picks.append(best)
        return chosen.bool()


def create_perfect_routers(
    *, model: PreTrainedModel, experts: torch.Tensor, config: MoeConfig
) -> list[PerfectRouter]:
    return [
        PerfectRouter(
            mlp=layer.mlp,
            experts=assignments.to(layer.mlp.down_proj.weight.device),
            config=config,
        )
        for layer, assignments in zip(model.get_decoder().layers, experts, strict=True)
    ]


class Evaluator:
    @torch.inference_mode()
    def __init__(
        self, *, model: PreTrainedModel, samples: list[list[int]], config: MoeConfig
    ) -> None:
        self.model = model
        self.samples = samples
        self.total = sum(map(len, samples))
        self.assistant = torch.cat(
            [written[1:] for written in mark_assistant_tokens(config=config, samples=samples)]
        )
        count = self.assistant.sum().item()
        self.caption = f"{len(self.assistant):,} tokens including {count:,} assistant tokens"
        self.dense = _hidden_states(model=model, samples=samples, description="dense model")
        self.results: dict[str, dict[str, str]] = {}

    @torch.inference_mode()
    def measure(self, *, name: str, routers: Sequence[Router | PerfectRouter]) -> None:
        for router in routers:
            router.eval()
            router.error.zero_()
        with routed_layers(model=self.model, mlps=routers):
            moe = _hidden_states(model=self.model, samples=self.samples, description=name)

        errors = torch.cat(
            [
                _token_errors(model=self.model, tokens=tokens, dense=reference, moe=output)
                for tokens, reference, output in zip(self.samples, self.dense, moe, strict=True)
            ]
        )
        layers = [router.error.item() / self.total for router in routers]
        metrics = {f"Layer {index}": f"{error:.1%}" for index, error in enumerate(layers)}
        metrics["Mean layer error"] = f"{fmean(layers):.1%}"
        for label, rows in (("all", errors), ("assistant", errors[self.assistant])):
            kl, ce_error = rows.mean(dim=0).tolist()
            metrics[f"KL divergence ({label})"] = f"{kl:.4f}"
            metrics[f"CE change ({label})"] = f"{ce_error:.4f}"
        self.results[name] = metrics

        table = Table("Metric", title="Error relative to the dense model", caption=self.caption)
        for router_name in self.results:
            table.add_column(router_name, justify="right")
        for metric in metrics:
            table.add_row(metric, *(result[metric] for result in self.results.values()))
            if metric == "Mean layer error":
                table.add_section()
        Console().print(table)


def _hidden_states(
    *, model: PreTrainedModel, samples: list[list[int]], description: str
) -> list[torch.Tensor]:
    hidden_states = []
    with terminal_progress() as progress:
        bar = progress.add_task(description, total=sum(map(len, samples)))
        for tokens in samples:
            chunks = []
            for chunk in replay(model=model, tokens=tokens):
                chunks.append(chunk.cpu())
                progress.advance(bar, len(chunk))
            hidden_states.append(torch.cat(chunks))
    return hidden_states


def _logits(*, model: PreTrainedModel, hidden: torch.Tensor) -> torch.Tensor:
    logits = model.lm_head(hidden).float()
    config = model.get_decoder().config
    if cap := getattr(config, "final_logit_softcapping", None):  # Muse Glimmer
        logits = cap * torch.tanh(logits * config.output_multiplier / cap)
    return logits


def _token_errors(
    *, model: PreTrainedModel, tokens: list[int], dense: torch.Tensor, moe: torch.Tensor
) -> torch.Tensor:
    device = model.lm_head.weight.device
    chunks = zip(
        dense[:-1].to(device).split(CHUNK),
        moe[:-1].to(device).split(CHUNK),
        torch.tensor(tokens[1:], device=device).split(CHUNK),
        strict=True,
    )
    errors = []
    for dense_chunk, moe_chunk, next_tokens in chunks:
        dense_log = _logits(model=model, hidden=dense_chunk).log_softmax(dim=-1)
        moe_log = _logits(model=model, hidden=moe_chunk).log_softmax(dim=-1)
        kl = kl_div(moe_log, dense_log, reduction="none", log_target=True).sum(dim=-1)
        dense_ce = nll_loss(dense_log, next_tokens, reduction="none")
        moe_ce = nll_loss(moe_log, next_tokens, reduction="none")
        errors.append(torch.stack([kl, moe_ce - dense_ce], dim=1).cpu())
    return torch.cat(errors)
