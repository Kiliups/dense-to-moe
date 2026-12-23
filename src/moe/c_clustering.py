from itertools import combinations

import torch
from sklearn.cluster import kmeans_plusplus

from shared import MoeConfig
from utils import SEED
from utils.log import logger, terminal_progress

SHARED_EXPERT = -1
MINIMUM_GAIN = 1e-9


def find_experts(*, grams: list[torch.Tensor], config: MoeConfig) -> torch.Tensor:
    with terminal_progress() as progress:
        experts = [
            _cluster_layer(gram=gram.cuda(), config=config).cpu()
            for gram in progress.track(grams, description="clustering")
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


def _cluster_layer(*, gram: torch.Tensor, config: MoeConfig) -> torch.Tensor:
    routed_neurons = config.experts * config.expert_width
    if routed_neurons > len(gram):
        raise ValueError(f"The experts need more than the layer's {len(gram)} neurons")

    weakest = gram.diagonal().argsort()[:routed_neurons]
    similarity = gram[weakest][:, weakest].double()
    similarity = (similarity + similarity.T) / similarity.trace()
    experts = _start_experts(similarity=similarity, config=config)

    similarity.fill_diagonal_(0)
    improved = True
    while improved:
        improved = False
        for first, second in combinations(experts, 2):
            improved |= _swap_best(similarity=similarity, first=first, second=second)

    assignments = torch.full((len(gram),), SHARED_EXPERT, device=gram.device)
    for expert, members in enumerate(experts):
        assignments[weakest[members]] = expert
    return assignments


def _start_experts(*, similarity: torch.Tensor, config: MoeConfig) -> list[torch.Tensor]:
    _, centers = kmeans_plusplus(similarity.cpu().numpy(), config.experts, random_state=SEED)
    to_centers = similarity[centers.tolist()]
    experts = []
    for to_center in to_centers:
        members = to_center.topk(config.expert_width).indices
        to_centers[:, members] = -torch.inf
        experts.append(members)
    return experts


def _swap_best(*, similarity: torch.Tensor, first: torch.Tensor, second: torch.Tensor) -> bool:
    between = similarity[first[:, None], second]
    first_gain = between.sum(dim=1) - similarity[first[:, None], first].sum(dim=1)
    second_gain = between.sum(dim=0) - similarity[second[:, None], second].sum(dim=1)
    gain = first_gain[:, None] + second_gain - 2 * between

    i, j = divmod(int(gain.argmax()), len(second))
    if gain[i, j] <= MINIMUM_GAIN:
        return False
    first[i], second[j] = second[j].clone(), first[i].clone()
    return True
