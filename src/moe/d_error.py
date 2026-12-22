import torch
from rich.console import Console
from rich.table import Table
from torch.nn.functional import kl_div, linear, nll_loss
from transformers import DynamicCache, PreTrainedModel

from moe.b_replay import CHUNK
from moe.c_clustering import SHARED_EXPERT
from moe.utils import mark_assistant_tokens
from shared import MoeConfig
from utils.log import terminal_progress


class PerfectRouter:
    """Approximate the dense output by greedily selecting experts and revising each pick."""

    def __init__(self, *, experts: torch.Tensor, config: MoeConfig) -> None:
        self.experts = experts
        self.shared = experts == SHARED_EXPERT
        self.active_experts = config.active_experts
        routed_neurons = experts.argsort()[self.shared.sum() :]
        self.members = routed_neurons.view(config.experts, config.expert_width)
        self.errors = []

    def route(  # noqa: PLR0917
        self, projection: torch.nn.Linear, inputs: tuple[torch.Tensor], dense: torch.Tensor
    ) -> torch.Tensor:
        activations = inputs[0]
        expert_activations = activations[0][:, self.members]
        expert_weights = projection.weight[:, self.members]
        outputs = torch.einsum("tew,hew->teh", expert_activations, expert_weights).float()
        chosen = self._choose_experts(overlaps=outputs @ outputs.mT)
        moe = linear(activations * (chosen[:, self.experts] | self.shared), projection.weight)
        errors = (dense - moe).float().norm(dim=-1) / dense.float().norm(dim=-1)
        self.errors.append(errors[0].cpu())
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


@torch.inference_mode()
def measure_error(
    *, model: PreTrainedModel, experts: torch.Tensor, samples: list[list[int]], config: MoeConfig
) -> None:
    dense = _hidden_states(model=model, samples=samples, description="dense model")
    routers = []
    for layer, layer_experts in zip(model.model.layers, experts, strict=True):
        projection = layer.mlp.down_proj
        router = PerfectRouter(experts=layer_experts.to(projection.weight.device), config=config)
        projection.register_forward_hook(router.route)
        routers.append(router)
    moe = _hidden_states(model=model, samples=samples, description="perfect router")

    errors = torch.cat(
        [
            _token_errors(model=model, tokens=tokens, dense=dense_hidden, moe=moe_hidden)
            for tokens, dense_hidden, moe_hidden in zip(samples, dense, moe, strict=True)
        ]
    )
    assistant = torch.cat(
        [written[1:] for written in mark_assistant_tokens(config=config, samples=samples)]
    )
    _print_layer_errors(routers=routers)
    table = Table("Tokens", "Count", "KL", "CE error", title="Perfect router error")
    for name, rows in (("all", errors), ("assistant", errors[assistant])):
        kl, ce_error = rows.mean(dim=0).tolist()
        table.add_row(name, str(len(rows)), f"{kl:.4f}", f"{ce_error:.4f}")
    Console().print(table)


def _print_layer_errors(*, routers: list[PerfectRouter]) -> None:
    errors = torch.stack([torch.cat(router.errors).mean() for router in routers])
    table = Table("Layer", "Error", title="Perfect router layer error")
    for name, error in [*enumerate(errors.tolist()), ("mean", errors.mean().item())]:
        table.add_row(str(name), f"{error:.1%}")
    Console().print(table)


def _hidden_states(
    *, model: PreTrainedModel, samples: list[list[int]], description: str
) -> list[torch.Tensor]:
    decoder = model.model
    hidden_states = []
    with terminal_progress() as progress:
        bar = progress.add_task(description, total=sum(map(len, samples)))
        for tokens in samples:
            cache = DynamicCache(config=decoder.config)
            chunks = []
            for chunk in torch.tensor(tokens, device=decoder.device).split(CHUNK):
                output = decoder(input_ids=chunk[None], past_key_values=cache, use_cache=True)
                chunks.append(output.last_hidden_state[0].cpu())
                progress.advance(bar, len(chunk))
            hidden_states.append(torch.cat(chunks))
    return hidden_states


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
        dense_log = model.lm_head(dense_chunk).float().log_softmax(dim=-1)
        moe_log = model.lm_head(moe_chunk).float().log_softmax(dim=-1)
        kl = kl_div(moe_log, dense_log, reduction="none", log_target=True).sum(dim=-1)
        dense_ce = nll_loss(dense_log, next_tokens, reduction="none")
        moe_ce = nll_loss(moe_log, next_tokens, reduction="none")
        errors.append(torch.stack([kl, moe_ce - dense_ce], dim=1).cpu())
    return torch.cat(errors)
