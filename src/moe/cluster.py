import torch
from sklearn.cluster import kmeans_plusplus

from shared import MoeConfig
from utils import SEED

STABLE = 4


def cluster(
    *, layers: list[tuple[torch.Tensor, torch.Tensor]], config: MoeConfig
) -> list[torch.Tensor]:
    """Return per layer the expert of every neuron, -1 for shared, as ExpertWeaver with fixed
    sizes."""
    # The neurons with the highest sum of square root contributions are shared, the rest routed.
    routed = torch.stack([r.argsort()[: config.experts * config.expert_width] for _, r in layers])
    features = torch.stack([p[:, r].T for (p, _), r in zip(layers, routed, strict=True)])
    parts = _kmeans(features=features, experts=config.experts, width=config.expert_width)
    return list(torch.full((len(layers), layers[0][0].shape[1]), -1).scatter_(1, routed, parts))


def _kmeans(*, features: torch.Tensor, experts: int, width: int) -> torch.Tensor:
    """Balanced k-means of every layer's neurons' profiles into experts of equal width."""
    centroids = torch.stack(
        [
            torch.from_numpy(kmeans_plusplus(layer.numpy(), experts, random_state=SEED)[0])
            for layer in features
        ]
    )
    features = features.to("cuda" if torch.cuda.is_available() else "cpu")
    centroids = centroids.to(features.device)
    parts = torch.full(features.shape[:2], -1, device=features.device)
    stable = 0
    while stable < STABLE:
        new = _assign(distance=torch.cdist(features, centroids), width=width)
        stable = stable + 1 if torch.equal(new, parts) else 0
        parts = new
        index = parts[..., None].expand_as(features)
        centroids = features.new_zeros(centroids.shape).scatter_add_(1, index, features).div_(width)
    return parts.cpu()


def _assign(*, distance: torch.Tensor, width: int) -> torch.Tensor:
    """Assign the (neuron, expert) pairs nearest first while the expert has room."""
    layers, neurons, experts = distance.shape
    # Every layer's experts get their own ids, so all layers fill their experts at once.
    offsets = torch.arange(layers, device=distance.device).repeat_interleave(neurons) * experts
    distance = distance.flatten(0, 1)
    parts = torch.full((len(distance),), -1, device=distance.device)
    room = torch.full((layers * experts,), width, device=distance.device)
    while (free := (parts < 0).nonzero()[:, 0]).numel():
        full = room.view(layers, experts)[offsets[free] // experts] == 0
        cost, expert = distance[free].masked_fill(full, torch.inf).min(dim=1)
        expert += offsets[free]
        by_cost = cost.argsort()
        free, expert, cost = free[by_cost], expert[by_cost], cost[by_cost]
        # Each expert accepts the nearest neurons that want it, as many as it has room for.
        by_expert = expert.argsort(stable=True)
        counts = expert.bincount(minlength=len(room))
        rank = torch.empty_like(by_expert)
        first = counts.cumsum(0) - counts
        rank[by_expert] = torch.arange(len(expert), device=expert.device) - first[expert[by_expert]]
        accepted = rank < room[expert]
        parts[free[accepted]] = expert[accepted]
        room -= expert[accepted].bincount(minlength=len(room))
    return (parts % experts).view(layers, neurons)
