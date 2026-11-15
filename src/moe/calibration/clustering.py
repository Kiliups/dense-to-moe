import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pymetis
import torch
from rich.progress import track

from moe.calibration.replay import layer_column


def choose_experts(  # noqa: PLR0913
    *,
    neurons_path: Path,
    path: Path,
    shared_neuron_ids: list[list[int]],
    neurons_per_layer: int,
    candidates: list[int],
    coverage: float,
) -> tuple[int, int, float]:
    # Picks the number of experts and the experts per token k, the same in every layer, so that a
    # token runs as few neurons as possible. For each candidate number of experts:
    # 1. cluster every layer's routed neurons into that many experts,
    # 2. count per token the experts it needs to hold coverage of its kept neurons,
    # 3. take k so that coverage of the tokens need at most k experts,
    # 4. count the neurons a token then runs: the shared expert plus k routed experts.
    # Saves the experts and returns the number of experts, k and the neurons per token and layer.
    num_layers = len(shared_neuron_ids)
    mean_shared_neurons = sum(len(shared) for shared in shared_neuron_ids) / num_layers
    # Every layer's experts get padded to the widest layer's, so that width sets the cost.
    max_routed_neurons = max(neurons_per_layer - len(shared) for shared in shared_neuron_ids)

    choices = []
    for num_experts in candidates:
        expert_ids, experts_needed = [], []
        layers = track(shared_neuron_ids, description=f"Clustering into {num_experts} experts")
        for layer, shared in enumerate(layers):
            layer_expert_ids = expert_clustering(
                neurons_path=neurons_path,
                layer=layer,
                shared_neuron_ids=shared,
                neurons_per_layer=neurons_per_layer,
                num_experts=num_experts,
            )
            kept = _kept_routed_neurons(
                neurons_path=neurons_path,
                layer=layer,
                shared_neuron_ids=shared,
                neurons_per_layer=neurons_per_layer,
            )
            expert_ids.append(list(layer_expert_ids))
            experts_needed.append(
                _experts_needed_per_token(
                    kept=kept,
                    expert_ids=layer_expert_ids,
                    num_experts=num_experts,
                    coverage=coverage,
                )
            )
        # Over every layer's tokens, since the badly covered tokens cause most of the quality loss.
        k = math.ceil(torch.cat(experts_needed).float().quantile(coverage).item())
        active_neurons = mean_shared_neurons + k * max_routed_neurons / num_experts
        choices.append((active_neurons, num_experts, k, expert_ids))

    active_neurons, num_experts, k, expert_ids = min(choices, key=lambda choice: choice[0])
    # One file for all layers, since many small files are slow on the share.
    path.write_text(
        json.dumps({"num_experts": num_experts, "experts_per_token": k, "expert_ids": expert_ids})
    )
    return num_experts, k, active_neurons


def _experts_needed_per_token(
    *, kept: torch.Tensor, expert_ids: list[int], num_experts: int, coverage: float
) -> torch.Tensor:
    # Per token, the fewest experts that hold coverage of its kept routed neurons, taking the
    # experts that hold the most of them first, as a perfect router would.
    # A 0/1 matrix with one row per routed neuron and one column per expert, 1 for its expert.
    experts = torch.as_tensor(np.asarray(expert_ids), device=kept.device)
    in_expert = torch.nn.functional.one_hot(experts, num_experts).float()
    # Per token and expert, how many of the token's kept neurons the expert holds.
    kept_per_expert = kept @ in_expert
    # Per token, the experts from fullest to emptiest, and how many kept neurons the first
    # 1, 2, 3, ... of them hold together.
    covered = kept_per_expert.sort(dim=1, descending=True).values.cumsum(dim=1)
    total = covered[:, -1:]
    # The experts still short of coverage, plus the one that reaches it.
    return (covered < coverage * total).sum(dim=1) + 1


def expert_clustering(
    *,
    neurons_path: Path,
    layer: int,
    shared_neuron_ids: list[int],
    neurons_per_layer: int,
    num_experts: int,
) -> list[int]:
    # Splits the routed neurons into num_experts groups of about equal size, cutting as few
    # co-activations as possible, so neurons often kept together end up in the same expert.
    # Returns per routed neuron in id order its expert.
    adjacency = _coactivation_graph_construction(
        neurons_path=neurons_path,
        layer=layer,
        shared_neuron_ids=shared_neuron_ids,
        neurons_per_layer=neurons_per_layer,
    )
    # METIS takes the graph as CSR: per neuron its neighbours and the edge weights, leaving out
    # the pairs never kept together.
    csr = adjacency.to_sparse_csr()
    _, expert_ids = pymetis.part_graph(
        num_experts,
        xadj=csr.crow_indices().cpu().numpy(),
        adjncy=csr.col_indices().cpu().numpy(),
        eweights=csr.values().int().cpu().numpy(),
    )
    return expert_ids


def _coactivation_graph_construction(
    *, neurons_path: Path, layer: int, shared_neuron_ids: list[int], neurons_per_layer: int
) -> torch.Tensor:
    # The graph of the routed neurons: entry (i, j) is how many tokens kept both i and j.
    kept = _kept_routed_neurons(
        neurons_path=neurons_path,
        layer=layer,
        shared_neuron_ids=shared_neuron_ids,
        neurons_per_layer=neurons_per_layer,
    )
    # @ is matrix multiplication. For neurons i and j it multiplies their 0/1 values per token and
    # adds them up. 1 * 1 = 1 only where a token kept both, so it counts the tokens that kept both.
    # It does this for every pair at once on the GPU, where a loop over the pairs would be too slow.
    adjacency = kept.T @ kept
    # The diagonal counts how often each neuron was kept, but METIS takes no self-loops.
    adjacency.fill_diagonal_(0)
    return adjacency


def _kept_routed_neurons(
    *, neurons_path: Path, layer: int, shared_neuron_ids: list[int], neurons_per_layer: int
) -> torch.Tensor:
    # A 0/1 matrix with one row per captured token and one column per routed neuron,
    # 1 where the token kept that neuron.
    column = pq.read_table(neurons_path, columns=[layer_column(layer=layer)]).column(0)
    # Per token, the ids of the neurons it kept, e.g. [[3, 7], [7, 9, 12]].
    # The file holds one chunk per sample, so they are joined into one array first.
    kept_ids_per_token = column.combine_chunks().field("neuron_ids")
    num_tokens = len(kept_ids_per_token)

    # Flattened into (token, neuron) pairs: tokens [0, 0, 1, 1, 1] and neurons [3, 7, 7, 9, 12].
    token_ids = np.repeat(np.arange(num_tokens), kept_ids_per_token.value_lengths())
    neuron_ids = kept_ids_per_token.flatten().to_numpy()

    # The shared expert runs for every token, so its neurons are removed.
    # Its ids are uids (layer * neurons_per_layer + neuron), so % gives the neuron in this layer.
    shared = np.array(shared_neuron_ids) % neurons_per_layer
    is_routed = ~np.isin(neuron_ids, shared)
    token_ids, neuron_ids = token_ids[is_routed], neuron_ids[is_routed]

    # The routed neurons renumbered 0, 1, ... in id order, so they fill the columns without gaps.
    routed = np.setdiff1d(np.arange(neurons_per_layer), shared)
    columns = np.searchsorted(routed, neuron_ids)
    kept = torch.zeros(num_tokens, len(routed), device="cuda")
    kept[token_ids, columns] = 1
    return kept
