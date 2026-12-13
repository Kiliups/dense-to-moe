import torch
from sklearn.cluster import kmeans_plusplus

from shared import MoeConfig
from utils import SEED

MAX_ITERS = 100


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
    """Balanced spherical k-means, weighting each neuron's direction by its profile norm."""
    seeds = []
    for layer in features:
        weights = layer.norm(dim=-1).clamp_min_(1e-8)
        unit = (layer / weights[:, None]).numpy()
        initial, _ = kmeans_plusplus(
            unit, experts, sample_weight=weights.numpy(), random_state=SEED
        )
        seeds.append(torch.from_numpy(initial))
    features = features.to("cuda" if torch.cuda.is_available() else "cpu")
    centroids = torch.stack(seeds).to(features.device)
    best = parts = torch.full(features.shape[:2], -1, device=features.device)
    best_score = features.new_full((len(features),), -torch.inf)
    for _ in range(MAX_ITERS):
        # Dotting raw profiles with unit centers gives norm-weighted cosine similarity.
        new = _assign(distance=-(features @ centroids.transpose(1, 2)), width=width)
        if torch.equal(new, parts):
            break
        parts = new
        index = parts[..., None].expand_as(features)
        sums = torch.zeros_like(centroids).scatter_add_(1, index, features)
        norms = sums.norm(dim=-1)
        centroids = sums / norms.clamp_min(1e-8)[..., None]
        # Balanced assignments can oscillate. Keep each layer's best alignment so far.
        score = norms.sum(dim=1)
        best = torch.where((score > best_score)[:, None], parts, best)
        best_score = best_score.maximum(score)
    return best.cpu()


def _assign(*, distance: torch.Tensor, width: int) -> torch.Tensor:
    """Prioritize neurons that lose the most alignment if denied their first choice."""
    layers, neurons, experts = distance.shape
    # Every layer's experts get their own ids, so all layers fill their experts at once.
    offsets = torch.arange(layers, device=distance.device).repeat_interleave(neurons) * experts
    distance = distance.flatten(0, 1)
    parts = torch.full((len(distance),), -1, device=distance.device)
    room = torch.full((layers * experts,), width, device=distance.device)
    while (free := (parts < 0).nonzero()[:, 0]).numel():
        full = room.view(layers, experts)[offsets[free] // experts] == 0
        available = distance[free].masked_fill(full, torch.inf)
        costs, choices = available.topk(min(2, experts), largest=False)
        expert = choices[:, 0] + offsets[free]
        order = (costs[:, -1] - costs[:, 0]).argsort(descending=True)
        free, expert = free[order], expert[order]
        by_expert = expert.argsort(stable=True)
        counts = expert.bincount(minlength=len(room))
        rank = torch.empty_like(by_expert)
        first = counts.cumsum(0) - counts
        rank[by_expert] = torch.arange(len(expert), device=expert.device) - first[expert[by_expert]]
        accepted = rank < room[expert]
        parts[free[accepted]] = expert[accepted]
        room -= expert[accepted].bincount(minlength=len(room))
    return (parts % experts).view(layers, neurons)
