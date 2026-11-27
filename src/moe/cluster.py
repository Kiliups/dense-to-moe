import pymetis
import torch

from moe.replay import Graph
from shared import MoeConfig

NEIGHBORS = 64  # strongest correlations kept per neuron to keep the METIS graph sparse
WEIGHT_SCALE = 1000  # METIS only takes integer edge weights


def cluster(*, graph: Graph, config: MoeConfig) -> torch.Tensor:
    """Return the expert of every neuron, -1 for shared."""
    parts = _metis(correlation=graph.correlation, experts=config.experts)
    parts = _balance(correlation=graph.correlation, parts=parts, width=config.expert_width)
    assignment = torch.full((len(graph.shared) + len(parts),), -1)
    assignment[~torch.isin(torch.arange(len(assignment)), graph.shared)] = parts
    return assignment


def _metis(*, correlation: torch.Tensor, experts: int) -> torch.Tensor:
    weights = correlation.clone().fill_diagonal_(0)
    edges = torch.zeros_like(weights, dtype=torch.bool)
    edges.scatter_(1, weights.topk(NEIGHBORS, dim=1).indices, value=True)
    edges |= edges.T.clone()
    rows, cols = edges.nonzero(as_tuple=True)
    xadj = torch.cat([torch.zeros(1, dtype=torch.int64), edges.sum(dim=1).cumsum(dim=0)])
    eweights = (weights[rows, cols] * WEIGHT_SCALE).round().clamp(min=1).int()
    _, parts = pymetis.part_graph(
        experts,
        xadj=xadj.numpy(),
        adjncy=cols.numpy(),
        eweights=eweights.numpy(),
        options=pymetis.Options(ufactor=1),
    )
    return torch.tensor(parts)


def _balance(*, correlation: torch.Tensor, parts: torch.Tensor, width: int) -> torch.Tensor:
    """Move neurons out of too large experts into the too small one they correlate with most."""
    experts = len(correlation) // width
    affinity = correlation @ torch.nn.functional.one_hot(parts, experts).float()
    sizes = parts.bincount(minlength=experts)
    while (sizes > width).any():
        gain = affinity - affinity.gather(1, parts[:, None])
        gain[sizes[parts] <= width] = -torch.inf
        gain[:, sizes >= width] = -torch.inf
        neuron, expert = divmod(int(gain.argmax()), experts)
        affinity[:, parts[neuron]] -= correlation[:, neuron]
        affinity[:, expert] += correlation[:, neuron]
        sizes[parts[neuron]] -= 1
        sizes[expert] += 1
        parts[neuron] = expert
    return parts
