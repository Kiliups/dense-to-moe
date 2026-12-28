import time
from collections.abc import Iterable, Iterator
from itertools import chain

import torch
from rich.console import Console
from rich.table import Table
from torch.nn.functional import kl_div, linear, nll_loss
from transformers import PreTrainedModel

from moe.b_replay import CHUNK, replay
from moe.c_clustering import SHARED_EXPERT, group_members
from moe.d_router import BATCH_SIZE, Router, mlp_activations, routed_layers
from moe.utils import Mlp, dense_mlps, mark_assistant_tokens, tf32
from shared import MoeConfig
from utils.log import LOG_TIME_FORMAT, terminal_progress

ROLES = ("assistant", "other")
TABLE_WIDTH = 190  # fits every step, so narrow terminals do not cut off the logged table


class PerfectRouter(torch.nn.Module):
    """Approximate the dense output by greedily selecting experts and revising each pick."""

    def __init__(self, *, mlp: Mlp, experts: torch.Tensor, config: MoeConfig) -> None:
        super().__init__()
        self.mlp = mlp
        self.experts = experts
        self.shared = experts == SHARED_EXPERT
        self.active_experts = config.active_experts
        self.members = group_members(experts=experts, count=config.experts)
        self.error = torch.zeros(2, device=experts.device)
        self.token_weights: Iterator[torch.Tensor] = iter(())

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        projection = self.mlp.down_proj
        activations = mlp_activations(mlp=self.mlp, hidden=hidden)
        dense = projection(activations)
        expert_weights = projection.weight[:, self.members]
        overlaps = [
            self._measure_overlaps(activations=batch, expert_weights=expert_weights)
            for batch in activations[0].split(BATCH_SIZE)
        ]
        chosen = self._choose_experts(overlaps=torch.cat(overlaps))
        moe = linear(activations * (chosen[:, self.experts] | self.shared), projection.weight)
        errors = (dense - moe).float().norm(dim=-1) / dense.float().norm(dim=-1)
        self.error += errors[0] @ next(self.token_weights).to(errors.device)
        return moe

    def _measure_overlaps(
        self, *, activations: torch.Tensor, expert_weights: torch.Tensor
    ) -> torch.Tensor:
        expert_activations = activations[:, self.members]
        outputs = torch.einsum("tew,hew->teh", expert_activations, expert_weights)
        return torch.bmm(outputs, outputs.mT, out_dtype=torch.float32)

    def _choose_experts(self, *, overlaps: torch.Tensor) -> torch.Tensor:
        # Each gain is the reduction in squared error from adding that expert alone.
        gains = 2 * overlaps.sum(dim=-1) - overlaps.diagonal(dim1=-2, dim2=-1)
        chosen = torch.zeros_like(gains)
        picks = []
        for _ in range(4 * self.active_experts):
            if len(picks) == self.active_experts:
                oldest = picks.pop(0)
                chosen.scatter_(1, oldest, 0)
                gains += 2 * overlaps.take_along_dim(oldest[:, :, None], dim=1)[:, 0]
            best = gains.masked_fill(chosen.bool(), -torch.inf).argmax(dim=-1, keepdim=True)
            chosen.scatter_(1, best, 1)
            gains -= 2 * overlaps.take_along_dim(best[:, :, None], dim=1)[:, 0]
            picks.append(best)
        return chosen.bool()


def create_perfect_routers(
    *, model: PreTrainedModel, experts: torch.Tensor, config: MoeConfig
) -> list[PerfectRouter]:
    return [
        PerfectRouter(
            mlp=mlp,
            experts=assignments.to(mlp.down_proj.weight.device),
            config=config,
        )
        for mlp, assignments in zip(dense_mlps(model=model), experts, strict=True)
    ]


class UnrestrictedNeurons(PerfectRouter):
    """Approximate the dense output with the same number of neurons from any expert."""

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:  # noqa: PLR0917
        projection = self.mlp.down_proj
        activations = mlp_activations(mlp=self.mlp, hidden=hidden)
        dense = projection(activations)
        chosen = self._choose_neurons(activations=activations[0].float())
        moe = linear(activations * chosen, projection.weight)
        errors = (dense - moe).float().norm(dim=-1) / dense.float().norm(dim=-1)
        self.error += errors[0] @ next(self.token_weights).to(errors.device)
        return moe

    @tf32()
    def _choose_neurons(self, *, activations: torch.Tensor) -> torch.Tensor:
        weight = self.mlp.down_proj.weight.float()
        half_energies = (activations * weight.norm(dim=0)).square() / 2
        idle = self.members[self.active_experts :].numel()
        chosen = torch.ones_like(activations, dtype=torch.bool)
        chosen.scatter_(1, half_energies.topk(idle, largest=False).indices, 0)
        remaining = linear(activations * ~chosen, weight)
        for _ in range(8):
            groups = torch.randperm(len(self.experts), device=weight.device)
            # Swap one pair in each of 8 groups. Many swaps at once overshoot, as they are similar.
            for neurons in groups.view(-1, self.members.shape[1]).split(8):
                active, outputs = chosen[:, neurons], activations[:, neurons]
                weights, energies = weight[:, neurons], half_energies[:, neurons]
                overlaps = outputs * torch.einsum("th,hgn->tgn", remaining, weights)
                removal = (
                    (energies + overlaps).masked_fill(~active, torch.inf).min(-1, keepdim=True)
                )
                addition = (
                    (energies - overlaps).masked_fill(active, torch.inf).min(-1, keepdim=True)
                )
                swap = (removal.values + addition.values < 0).float()
                change = torch.zeros_like(outputs).scatter_(-1, addition.indices, swap)
                change.scatter_(-1, removal.indices, -swap)
                remaining -= torch.einsum("tgn,hgn->th", outputs * change, weights)
                chosen[:, neurons] = active ^ change.bool()
        return chosen


class Evaluator:
    @torch.inference_mode()
    def __init__(
        self, *, model: PreTrainedModel, samples: list[list[int]], config: MoeConfig
    ) -> None:
        self.model = model
        self.samples = samples
        marks = mark_assistant_tokens(config=config, samples=samples)
        self.assistant = torch.cat([written[1:] for written in marks])
        # Each position predicts the next token. The last one predicts none and counts as other.
        self.roles = [
            torch.stack([chunk, ~chunk], dim=1).float()
            for written in marks
            for chunk in written.roll(-1).split(CHUNK)
        ]
        assistant = int(self.assistant.sum())
        other = len(self.assistant) - assistant
        self.caption = f"{assistant:,} assistant tokens and {other:,} other tokens"
        self.dense = final_hidden_states(model=model, samples=samples, description="dense model")
        self.results: dict[str, dict[str, list[str]]] = {}  # one value per role

    @torch.inference_mode()
    def measure(self, *, name: str, mlps: Iterable[torch.nn.Module]) -> None:
        # Only routers on the dense weights have a layer error.
        routers = [mlp for mlp in mlps if isinstance(mlp, Router | PerfectRouter)]
        for router in routers:
            router.eval()
            router.error = torch.zeros(2, device=router.experts.device)
            router.token_weights = iter(self.roles)
        with routed_layers(model=self.model, mlps=mlps):
            moe = final_hidden_states(model=self.model, samples=self.samples, description=name)

        errors = torch.cat(
            [
                _token_errors(model=self.model, tokens=tokens, dense=reference, moe=output)
                for tokens, reference, output in zip(self.samples, self.dense, moe, strict=True)
            ]
        )
        metrics = {}
        if routers:
            layers = torch.stack([router.error.cpu() for router in routers])
            layers /= torch.cat(self.roles).sum(dim=0)
            for index, layer in enumerate(layers.tolist()):
                metrics[f"Layer {index}"] = [f"{error:.1%}" for error in layer]
            metrics["Mean layer"] = [f"{error:.1%}" for error in layers.mean(dim=0).tolist()]
        kl, ce_change = torch.stack(
            [errors[self.assistant].mean(dim=0), errors[~self.assistant].mean(dim=0)], dim=1
        ).tolist()
        metrics["KL divergence"] = [f"{value:.4f}" for value in kl]
        metrics["CE change"] = [f"{value:.4f}" for value in ce_change]
        self.results[name] = metrics

        title = f"{time.strftime(LOG_TIME_FORMAT)} Error relative to the dense model"
        table = Table(title=title, caption=self.caption)
        table.add_column("Metric", no_wrap=True, vertical="bottom")
        for step in self.results:
            for role in ROLES:
                header = "\n".join([*step.split(), role])
                table.add_column(header, justify="right", vertical="bottom")
        for metric in next(iter(self.results.values())):
            if metric in ("Mean layer", "KL divergence"):
                table.add_section()
            cells = [result.get(metric, [""] * len(ROLES)) for result in self.results.values()]
            table.add_row(metric, *chain.from_iterable(cells))
        Console(width=TABLE_WIDTH).print(table)


def measure_unrestricted(
    *, evaluator: Evaluator, perfect: list[PerfectRouter], config: MoeConfig
) -> None:
    """Estimate the lowest error that the active neurons allow without experts."""
    unrestricted = [
        UnrestrictedNeurons(mlp=router.mlp, experts=router.experts, config=config)
        for router in perfect
    ]
    evaluator.measure(name="Unrestricted neurons", mlps=unrestricted)


def final_hidden_states(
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


def compute_logits(*, model: PreTrainedModel, hidden: torch.Tensor) -> torch.Tensor:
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
        dense_log = compute_logits(model=model, hidden=dense_chunk).log_softmax(dim=-1)
        moe_log = compute_logits(model=model, hidden=moe_chunk).log_softmax(dim=-1)
        kl = kl_div(moe_log, dense_log, reduction="none", log_target=True).sum(dim=-1)
        dense_ce = nll_loss(dense_log, next_tokens, reduction="none")
        moe_ce = nll_loss(moe_log, next_tokens, reduction="none")
        errors.append(torch.stack([kl, moe_ce - dense_ce], dim=1).cpu())
    return torch.cat(errors)
