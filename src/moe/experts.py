import sys

import torch
from sklearn.cluster import kmeans_plusplus
from transformers import PreTrainedModel

from moe.layer import alignment
from moe.model import feed
from moe.samples import Sample
from shared import MoeConfig
from utils import SEED
from utils.log import logger

SKETCH_SIZE = 2048
MAX_ITERATIONS = 100

type Profile = tuple[torch.Tensor, torch.Tensor]


def find_experts(
    *, model: PreTrainedModel, samples: list[Sample], config: MoeConfig
) -> list[torch.Tensor]:
    logger.info("replay")
    profiles = _profile(model=model, samples=samples, config=config)
    logger.info("clustering")
    return cluster(profiles=profiles, config=config)


def _profile(*, model: PreTrainedModel, samples: list[Sample], config: MoeConfig) -> list[Profile]:
    profiles = [
        NeuronProfile(mlp=layer.mlp, reconstruction=config.reconstruction_routing)
        for layer in model.get_decoder().layers
    ]
    feed(model=model, samples=samples, description="replaying")
    return [profile.finish() for profile in profiles]


class NeuronProfile:
    def __init__(self, *, mlp: torch.nn.Module, reconstruction: bool) -> None:
        self._reconstruction = reconstruction
        self._weight_norms = mlp.down_proj.weight.detach().float().norm(dim=0)
        self._sqrt_sums = torch.zeros_like(self._weight_norms)
        self._sketch = self._weight_norms.new_zeros(SKETCH_SIZE, len(self._weight_norms))
        self._sign_sums = self._weight_norms.new_zeros(SKETCH_SIZE)
        self._generator = torch.Generator(self._weight_norms.device).manual_seed(SEED)
        self._hook = mlp.down_proj.register_forward_hook(self._record)

    def _record(  # noqa: PLR0917
        self, down_proj: torch.nn.Linear, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        activations = inputs[0][0]
        contributions = activations.float().abs() * self._weight_norms
        self._sqrt_sums += contributions.sqrt().sum(dim=0)
        if self._reconstruction:
            contributions = alignment(
                activations=activations, weight=down_proj.weight, target=output[0]
            )
        bits = torch.randint(
            2,
            (SKETCH_SIZE, len(contributions)),
            generator=self._generator,
            device=contributions.device,
            dtype=torch.bfloat16,
        )
        signs = bits * 2 - 1
        self._sketch += torch.mm(signs, contributions.bfloat16(), out_dtype=torch.float32)
        self._sign_sums += signs.sum(dim=1, dtype=torch.float32)

    def finish(self) -> Profile:
        self._hook.remove()
        mean_direction = self._sign_sums / self._sign_sums.norm()
        centered = self._sketch - mean_direction[:, None] * (mean_direction @ self._sketch)
        return centered.cpu(), self._sqrt_sums.cpu()


def cluster(*, profiles: list[Profile], config: MoeConfig) -> list[torch.Tensor]:
    routed = torch.stack(
        [sqrt_sums.argsort()[: config.experts * config.expert_width] for _, sqrt_sums in profiles]
    )
    features = torch.stack(
        [sketch[:, neurons].T for (sketch, _), neurons in zip(profiles, routed, strict=True)]
    )
    experts = _kmeans(features=features, experts=config.experts, width=config.expert_width)
    shared = torch.full((len(profiles), profiles[0][0].shape[1]), -1)
    return list(shared.scatter_(1, routed, experts))


def _kmeans(*, features: torch.Tensor, experts: int, width: int) -> torch.Tensor:
    centroids = torch.stack([_seed_centroids(layer=layer, experts=experts) for layer in features])
    features = features.to("cuda" if torch.cuda.is_available() else "cpu")
    centroids = centroids.to(features.device)
    best = parts = torch.full(features.shape[:2], -1, device=features.device)
    best_score = features.new_full((len(features),), -torch.inf)
    for _ in range(MAX_ITERATIONS):
        new = _assign(distance=-(features @ centroids.transpose(1, 2)), width=width)
        if torch.equal(new, parts):
            break
        parts = new
        index = parts[..., None].expand_as(features)
        sums = torch.zeros_like(centroids).scatter_add_(1, index, features)
        norms = sums.norm(dim=-1)
        centroids = sums / norms.clamp_min(1e-8)[..., None]
        score = norms.sum(dim=1)
        best = torch.where((score > best_score)[:, None], parts, best)
        best_score = best_score.maximum(score)
    return best.cpu()


def _seed_centroids(*, layer: torch.Tensor, experts: int) -> torch.Tensor:
    norms = layer.norm(dim=-1).clamp_min_(1e-8)
    directions = (layer / norms[:, None]).numpy()
    centroids, _ = kmeans_plusplus(
        directions, experts, sample_weight=norms.numpy(), random_state=SEED
    )
    return torch.from_numpy(centroids)


def _assign(*, distance: torch.Tensor, width: int) -> torch.Tensor:
    layers, neurons, experts = distance.shape
    device = distance.device
    offsets = torch.arange(layers, device=device).repeat_interleave(neurons) * experts
    distance = distance.flatten(0, 1)
    parts = torch.full((len(distance),), -1, device=device)
    room = torch.full((layers * experts,), width, device=device)
    while (free := (parts < 0).nonzero()[:, 0]).numel():
        filled = room.view(layers, experts)[offsets[free] // experts] == 0
        costs, choices = (
            distance[free].masked_fill(filled, torch.inf).topk(min(2, experts), largest=False)
        )
        expert = choices[:, 0] + offsets[free]
        regret_order = (costs[:, -1] - costs[:, 0]).argsort(descending=True)
        free, expert = free[regret_order], expert[regret_order]
        by_expert = expert.argsort(stable=True)
        counts = expert.bincount(minlength=len(room))
        first = counts.cumsum(0) - counts
        rank = torch.empty_like(by_expert)
        rank[by_expert] = torch.arange(len(expert), device=device) - first[expert[by_expert]]
        accepted = rank < room[expert]
        parts[free[accepted]] = expert[accepted]
        room -= expert[accepted].bincount(minlength=len(room))
    return (parts % experts).view(layers, neurons)


def save_experts(*, assignments: list[torch.Tensor], config: MoeConfig) -> None:
    torch.save(torch.stack(assignments).short(), config.log / "experts.pt")


def load_experts(*, config: MoeConfig) -> list[torch.Tensor] | None:
    runs = (
        path
        for path in config.log.parents[1].glob("*/*/experts.pt")
        if config.same_model(run=path.parent)
    )
    if not (path := max(runs, key=lambda path: path.parent.name, default=None)):
        sys.exit("--resume-experts found no experts")
    previous = path.with_name("splits.json")
    if not previous.exists() or previous.read_bytes() != (config.log / "splits.json").read_bytes():
        logger.warning(
            "Saved experts have a different or unknown split or routing mode. Replaying."
        )
        return None
    logger.info(f"experts: {path}")
    assignments = list(torch.load(path).long())
    for layer in assignments:
        counts = layer[layer >= 0].bincount()
        if len(counts) != config.experts or (counts != config.expert_width).any():
            sys.exit("saved experts do not match experts and expert_width; use --resume")
    return assignments
