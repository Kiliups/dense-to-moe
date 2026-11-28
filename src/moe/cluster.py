import torch

from shared import MoeConfig
from utils import SEED

ITERATIONS = 100  # k-means steps at most, it stops earlier once no neuron changes its expert


def cluster(*, profiles: torch.Tensor, config: MoeConfig) -> torch.Tensor:
    """Return the expert of every neuron, -1 for shared, as ExpertWeaver with fixed sizes."""
    # The neurons with the highest absolute average activation are shared, the rest are routed.
    routed = profiles.mean(dim=0).abs().argsort()[: config.experts * config.expert_width]
    assignment = torch.full((profiles.shape[1],), -1)
    assignment[routed] = _kmeans(
        features=profiles[:, routed].T, experts=config.experts, width=config.expert_width
    )
    return assignment


def _kmeans(*, features: torch.Tensor, experts: int, width: int) -> torch.Tensor:
    """Balanced k-means of the neurons' activation profiles into experts of equal width."""
    features = features.to("cuda" if torch.cuda.is_available() else "cpu")
    generator = torch.Generator().manual_seed(SEED)
    centroids = features[torch.randperm(len(features), generator=generator)[:experts]]
    parts = torch.full((len(features),), -1, device=features.device)
    for _ in range(ITERATIONS):
        new = _assign(distance=torch.cdist(features, centroids), width=width)
        if torch.equal(new, parts):
            break
        parts = new
        centroids = features.new_zeros(experts, features.shape[1]).index_add_(0, parts, features)
        centroids /= width
    return parts.cpu()


def _assign(*, distance: torch.Tensor, width: int) -> torch.Tensor:
    """Assign the (neuron, expert) pairs nearest first while the expert has room."""
    parts = torch.full((len(distance),), -1, device=distance.device)
    room = torch.full((distance.shape[1],), width, device=distance.device)
    while (free := (parts < 0).nonzero()[:, 0]).numel():
        cost, expert = distance[free].masked_fill(room == 0, torch.inf).min(dim=1)
        by_cost = cost.argsort()
        free, expert, cost = free[by_cost], expert[by_cost], cost[by_cost]
        # Each expert accepts the nearest neurons that want it, as many as it has room for.
        by_expert = expert.argsort(stable=True)
        counts = expert.bincount(minlength=len(room))
        rank = torch.empty_like(by_expert)
        first = counts.cumsum(0) - counts
        rank[by_expert] = torch.arange(len(expert), device=expert.device) - first[expert[by_expert]]
        accepted = rank < room[expert]
        # Once an expert fills, the farther neurons may want another one, so they wait a round.
        fills = accepted & (rank == room[expert] - 1)
        if fills.any():
            accepted &= cost <= cost[fills].min()
        parts[free[accepted]] = expert[accepted]
        room -= expert[accepted].bincount(minlength=len(room))
    return parts
