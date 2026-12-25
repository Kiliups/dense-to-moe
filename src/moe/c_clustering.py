import torch
from sklearn.cluster import kmeans_plusplus

from shared import MoeConfig
from utils.constants import SEED
from utils.log import logger, terminal_progress

SHARED_EXPERT = -1
MINIMUM_GAIN = 1e-9


def find_experts(
    *, grams: list[torch.Tensor], strengths: list[torch.Tensor], config: MoeConfig
) -> torch.Tensor:
    with terminal_progress() as progress:
        experts = [
            _cluster_layer(gram=gram.cuda(), strengths=strength.cuda(), config=config).cpu()
            for gram, strength in zip(
                progress.track(grams, description="clustering"), strengths, strict=True
            )
        ]
    logger.info("clustered all %d layers", len(grams))
    return torch.stack(experts)


def shuffle_experts(*, experts: torch.Tensor) -> torch.Tensor:
    """Regroup each layer's routed neurons at random and keep its shared expert."""
    generator = torch.Generator().manual_seed(SEED)
    shuffled = experts.clone()
    for assignments in shuffled:
        routed = assignments[assignments != SHARED_EXPERT]
        order = torch.randperm(len(routed), generator=generator)
        assignments[assignments != SHARED_EXPERT] = routed[order]
    return shuffled


def group_members(*, experts: torch.Tensor, count: int) -> torch.Tensor:
    return experts.argsort()[(experts == SHARED_EXPERT).sum() :].view(count, -1)


def _cluster_layer(
    *, gram: torch.Tensor, strengths: torch.Tensor, config: MoeConfig
) -> torch.Tensor:
    routed_neurons = config.experts * config.expert_width
    if routed_neurons > len(gram):
        raise ValueError(f"The experts need more than the layer's {len(gram)} neurons")

    weakest = strengths.argsort()[:routed_neurons]
    similarity = gram[weakest][:, weakest].double()
    similarity = (similarity + similarity.T) / similarity.trace()
    experts = _start_experts(similarity=similarity, config=config)

    similarity.fill_diagonal_(0)
    rounds = pair_rounds(count=config.experts, device=gram.device)
    improved = True
    while improved:
        improved = False
        for first, second in rounds:
            improved |= _swap_best(
                similarity=similarity, experts=experts, first=first, second=second
            )

    assignments = torch.full((len(gram),), SHARED_EXPERT, device=gram.device)
    for expert, members in enumerate(experts):
        assignments[weakest[members]] = expert
    return assignments


def _start_experts(*, similarity: torch.Tensor, config: MoeConfig) -> torch.Tensor:
    _, centers = kmeans_plusplus(similarity.cpu().numpy(), config.experts, random_state=SEED)
    to_centers = similarity[centers.tolist()]
    experts = []
    for to_center in to_centers:
        members = to_center.topk(config.expert_width).indices
        to_centers[:, members] = -torch.inf
        experts.append(members)
    return torch.stack(experts)


def pair_rounds(*, count: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Cover every pair of experts once, with each expert at most once per round."""
    first = torch.arange(count, device=device)
    rounds = []
    for total in range(count):
        second = (total - first) % count
        rounds.append((first[first < second], second[first < second]))
    return rounds


def _swap_best(
    *, similarity: torch.Tensor, experts: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    """Make the best swap in each pair. Pairs that share no expert do not affect each other."""
    left, right = experts[first], experts[second]
    between = similarity[left[:, :, None], right[:, None]]
    left_gain = between.sum(dim=2) - similarity[left[:, :, None], left[:, None]].sum(dim=2)
    right_gain = between.sum(dim=1) - similarity[right[:, :, None], right[:, None]].sum(dim=2)
    gain = left_gain[:, :, None] + right_gain[:, None] - 2 * between

    best, position = gain.flatten(start_dim=1).max(dim=1)
    i, j = position // experts.shape[1], position % experts.shape[1]
    improved = best > MINIMUM_GAIN
    left_neuron, right_neuron = experts[first, i], experts[second, j]
    experts[first, i] = torch.where(improved, right_neuron, left_neuron)
    experts[second, j] = torch.where(improved, left_neuron, right_neuron)
    return improved.any()
