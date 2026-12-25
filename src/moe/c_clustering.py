import math

import numpy as np
import torch

from shared import MoeConfig
from utils.constants import SEED

SHARED_EXPERT = -1
MINIMUM_GAIN = 1e-9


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


def find_experts(
    *, grams: list[torch.Tensor], strengths: list[torch.Tensor], config: MoeConfig
) -> torch.Tensor:
    """Cluster all layers at once, so that they share the many small GPU operations."""
    routed_neurons = config.experts * config.expert_width
    if routed_neurons > len(grams[0]):
        raise ValueError(f"The experts need more than the layer's {len(grams[0])} neurons")

    device = grams[0].device
    weakest = [strength.to(device).argsort()[:routed_neurons] for strength in strengths]
    shape = (len(grams), routed_neurons, routed_neurons)
    similarities = torch.empty(shape, dtype=torch.float64, device=device)
    starts = []
    for similarity, gram, routed in zip(similarities, grams, weakest, strict=True):
        products = gram.to(device)[routed][:, routed].double()
        similarity.copy_((products + products.T) / products.trace())
        starts.append(_start_experts(similarity=similarity, config=config))
        similarity.fill_diagonal_(0)

    experts = torch.cat(starts)
    first_experts = torch.arange(0, len(experts), config.experts, device=device)[:, None]
    rounds = [
        ((first_experts + first).flatten(), (first_experts + second).flatten())
        for first, second in pair_rounds(count=config.experts, device=device)
    ]
    improved = True
    while improved:
        improved = False
        for first, second in rounds:
            improved |= _swap_best(
                similarities=similarities, experts=experts, first=first, second=second
            )

    assignments = torch.full((len(grams), len(grams[0])), SHARED_EXPERT, device=device)
    for index, members in enumerate(experts):
        layer, expert = divmod(index, config.experts)
        assignments[layer, weakest[layer][members]] = expert
    return assignments.cpu()


def _start_experts(*, similarity: torch.Tensor, config: MoeConfig) -> torch.Tensor:
    to_centers = similarity[_pick_centers(similarity=similarity, count=config.experts)]
    experts = []
    for to_center in to_centers:
        members = to_center.topk(config.expert_width).indices
        to_centers[:, members] = -torch.inf
        experts.append(members)
    return torch.stack(experts)


def _pick_centers(*, similarity: torch.Tensor, count: int) -> torch.Tensor:
    """Run scikit-learn's greedy k-means++ on the GPU with the same random draws."""
    random = np.random.RandomState(SEED)
    norms = similarity.square().sum(dim=1)
    closest = torch.full_like(norms, torch.inf)
    candidates = torch.tensor([int(random.uniform() * len(norms))], device=norms.device)
    centers = []
    for _ in range(count):
        distances = norms[candidates, None] + norms - 2 * similarity[candidates] @ similarity
        distances = distances.clamp(min=0).minimum(closest)
        best = distances.sum(dim=1).argmin()
        centers.append(candidates[best])
        closest = distances[best]
        potential = closest.cumsum(dim=0)
        draws = torch.from_numpy(random.uniform(size=2 + int(math.log(count)))).to(norms.device)
        candidates = torch.searchsorted(potential, draws * potential[-1])
    return torch.stack(centers)


def pair_rounds(*, count: int, device: torch.device) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Cover every pair of experts once, with each expert at most once per round."""
    first = torch.arange(count, device=device)
    rounds = []
    for total in range(count):
        second = (total - first) % count
        rounds.append((first[first < second], second[first < second]))
    return rounds


def _swap_best(
    *, similarities: torch.Tensor, experts: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    """Make the best swap in each pair. Pairs that share no expert do not affect each other."""
    left, right = experts[first], experts[second]
    layer = (first * len(similarities) // len(experts))[:, None, None]
    between = similarities[layer, left[:, :, None], right[:, None]]
    left_within = similarities[layer, left[:, :, None], left[:, None]]
    right_within = similarities[layer, right[:, :, None], right[:, None]]
    left_gain = between.sum(dim=2) - left_within.sum(dim=2)
    right_gain = between.sum(dim=1) - right_within.sum(dim=2)
    gain = left_gain[:, :, None] + right_gain[:, None] - 2 * between

    best, position = gain.flatten(start_dim=1).max(dim=1)
    i, j = position // experts.shape[1], position % experts.shape[1]
    improved = best > MINIMUM_GAIN
    left_neuron, right_neuron = experts[first, i], experts[second, j]
    experts[first, i] = torch.where(improved, right_neuron, left_neuron)
    experts[second, j] = torch.where(improved, left_neuron, right_neuron)
    return improved.any()
