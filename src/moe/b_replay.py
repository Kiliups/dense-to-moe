from collections.abc import Iterator
from typing import Any

import torch
from torch.nn.functional import normalize
from transformers import DynamicCache, PreTrainedModel

from moe.c_clustering import find_experts
from moe.utils import decoder_layers, dense_mlps, tf32, weigh_tokens
from shared import MoeConfig
from utils.log import logger, terminal_progress

CHUNK = 2048
LAYERS_PER_PASS = 8  # each layer's similarity matrix takes 1.2 GB of GPU memory
NEURONS_PER_BLOCK = 2048


def replay(*, model: PreTrainedModel, tokens: list[int]) -> Iterator[torch.Tensor]:
    decoder = model.get_decoder()
    cache = DynamicCache(config=decoder.config)
    for chunk in torch.tensor(tokens, device=decoder.device).split(CHUNK):
        output = decoder(input_ids=chunk[None], cache=cache, use_cache=True)
        yield output.last_hidden_state[0]


class ContributionGram:
    def __init__(self, *, projection: torch.nn.Linear) -> None:
        width = projection.in_features
        self.gram = projection.weight.new_zeros(width, width, dtype=torch.float32)
        self.weight_norms = projection.weight.float().norm(dim=0)
        self.strengths = torch.zeros_like(self.weight_norms)
        self.token_weights: Iterator[torch.Tensor] = iter(())
        self.hook = projection.register_forward_hook(self.record)

    def record(  # noqa: PLR0917
        self, projection: torch.nn.Linear, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        # Project each neuron's contribution onto the direction of the MLP output.
        activations = inputs[0][0]
        direction = normalize(output[0].float(), dim=-1).to(activations.dtype)
        contributions = activations.float() * (direction @ projection.weight).float()
        weights = next(self.token_weights).to(contributions.device, non_blocking=True)
        # Without squaring, neurons that matter on many tokens outrank those with a few peaks.
        strengths = activations.float().abs() * self.weight_norms
        self.strengths += weights @ (strengths / output[0].float().norm(dim=-1, keepdim=True))
        weighted = contributions * weights[:, None]
        # The matrix is symmetric, so compute only the blocks on and above the diagonal.
        with tf32():
            for start in range(0, len(self.gram), NEURONS_PER_BLOCK):
                rows = slice(start, start + NEURONS_PER_BLOCK)
                self.gram[rows, start:].addmm_(contributions[:, rows].T, weighted[:, start:])

    def finish(self) -> torch.Tensor:
        self.hook.remove()
        self.gram.triu_()
        return self.gram.add_(self.gram.triu(diagonal=1).T)


@torch.inference_mode()
def cluster_neurons(
    *, model: PreTrainedModel, samples: list[list[int]], config: MoeConfig
) -> torch.Tensor:
    decoder = model.get_decoder()
    device = decoder.device
    layers, mlps = decoder_layers(model=model), dense_mlps(model=model)
    layer_types, norm = decoder.config.layer_types, decoder.norm
    attentions: list[Any] = [
        getattr(layer, "linear_attn", None) or layer.self_attn for layer in layers
    ]
    # Each pass has its own cache, so its layers count from zero.
    for index, attention in enumerate(attentions):
        attention.layer_idx = index % LAYERS_PER_PASS
    # The next layer needs the unnormalized residual stream.
    decoder.norm = torch.nn.Identity()
    conversations = [
        [
            decoder.get_input_embeddings()(chunk[None]).cpu()
            for chunk in torch.tensor(tokens, device=device).split(CHUNK)
        ]
        for tokens in samples
    ]
    token_weights = weigh_tokens(config=config, samples=samples)
    experts = []

    with terminal_progress() as progress:
        bar = progress.add_task("replaying", total=len(layers) * sum(map(len, samples)))
        for start in range(0, len(layers), LAYERS_PER_PASS):
            stop = min(start + LAYERS_PER_PASS, len(layers))
            decoder.layers = layers[start:stop]
            # Mask construction requires a full attention entry even for linear attention.
            decoder.config.layer_types = [*layer_types[start:stop], "full_attention"]
            recorders = [ContributionGram(projection=mlp.down_proj) for mlp in mlps[start:stop]]
            progress.update(bar, description=f"replaying layers {start + 1}-{stop}/{len(layers)}")
            for chunks, weights in zip(conversations, token_weights, strict=True):
                for recorder in recorders:
                    recorder.token_weights = iter(weights.split(CHUNK))
                cache = DynamicCache(config=decoder.config)
                for position, chunk in enumerate(chunks):
                    inputs = chunk.to(device, non_blocking=True)
                    output = decoder(inputs_embeds=inputs, cache=cache, use_cache=True)
                    chunks[position] = output.last_hidden_state.to("cpu", non_blocking=True)
                    progress.advance(bar, len(recorders) * chunk.shape[1])
            grams = [recorder.finish() for recorder in recorders]
            strengths = [recorder.strengths for recorder in recorders]
            # This also waits until the outputs have arrived in CPU memory.
            experts.append(find_experts(grams=grams, strengths=strengths, config=config))
            grams = recorder = recorders = None  # free the GPU memory before the next pass

    for index, attention in enumerate(attentions):
        attention.layer_idx = index
    decoder.layers, decoder.config.layer_types, decoder.norm = layers, layer_types, norm
    logger.info("replayed and clustered all %d layers", len(layers))
    return torch.cat(experts)
