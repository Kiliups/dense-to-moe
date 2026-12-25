from collections.abc import Iterator

import torch
from transformers import DynamicCache, PreTrainedModel

from moe.utils import weigh_tokens
from shared import MoeConfig
from utils.log import logger, terminal_progress

CHUNK = 2048
LAYERS_PER_PASS = 8  # each layer's fit takes 0.5 GB of GPU memory
DAMPING = 1e-3  # keeps the fit solvable when inputs are nearly dependent


def replay(
    *, model: PreTrainedModel, tokens: list[int], chunk_size: int = CHUNK
) -> Iterator[torch.Tensor]:
    decoder = model.get_decoder()
    cache = DynamicCache(config=decoder.config)
    for chunk in torch.tensor(tokens, device=decoder.device).split(chunk_size):
        output = decoder(input_ids=chunk[None], cache=cache, use_cache=True)
        yield output.last_hidden_state[0]


class ContributionFit:
    """Fit each neuron's contribution as a linear function of the router's input."""

    def __init__(self, *, mlp: torch.nn.Module) -> None:
        weight = mlp.down_proj.weight
        hidden, neurons = weight.shape
        self.input_gram = weight.new_zeros(hidden, hidden, dtype=torch.float32)
        self.covariance = weight.new_zeros(hidden, neurons, dtype=torch.float32)
        self.weight_norms = weight.float().norm(dim=0)
        self.strengths = torch.zeros_like(self.weight_norms)
        self.token_weights: Iterator[torch.Tensor] = iter(())
        self.hooks = [
            mlp.register_forward_pre_hook(self.keep_inputs),
            mlp.down_proj.register_forward_hook(self.record),
        ]

    def keep_inputs(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        self.router_inputs = inputs[0][0].float()

    def record(  # noqa: PLR0917
        self, projection: torch.nn.Linear, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        # Measure each neuron's share of the MLP output. The router loss is relative too.
        activations = inputs[0][0]
        output_norms = output[0].float().norm(dim=-1, keepdim=True)
        direction = (output[0].float() / output_norms.square()).to(activations.dtype)
        contributions = activations.float() * (direction @ projection.weight).float()
        weights = next(self.token_weights).to(contributions.device)
        # Without squaring, neurons that matter on many tokens outrank those with a few peaks.
        strengths = activations.float().abs() * self.weight_norms
        self.strengths += weights @ (strengths / output_norms)
        weighted_inputs = (self.router_inputs * weights[:, None]).T
        torch.backends.cuda.matmul.allow_tf32 = True
        self.input_gram.addmm_(weighted_inputs, self.router_inputs)
        self.covariance.addmm_(weighted_inputs, contributions)
        torch.backends.cuda.matmul.allow_tf32 = False

    def finish(self) -> torch.Tensor:
        """Return one column per neuron. Their inner products compare the fitted contributions."""
        for hook in self.hooks:
            hook.remove()
        input_gram = self.input_gram.double()
        input_gram.diagonal().mul_(1 + DAMPING)
        factor = torch.linalg.cholesky(input_gram)
        fit = torch.linalg.solve_triangular(factor, self.covariance.double(), upper=False)
        return fit.float().cpu()


@torch.inference_mode()
def measure_neurons(
    *, model: PreTrainedModel, samples: list[list[int]], config: MoeConfig
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    decoder = model.get_decoder()
    device = decoder.device
    layers, layer_types, norm = decoder.layers, decoder.config.layer_types, decoder.norm
    attentions = [getattr(layer, "linear_attn", None) or layer.self_attn for layer in layers]
    # Each pass has its own cache, so its layers count from zero.
    for index, attention in enumerate(attentions):
        attention.layer_idx = index % LAYERS_PER_PASS
    # The next layer needs the unnormalized residual stream.
    decoder.norm = torch.nn.Identity()
    conversations = [
        [
            decoder.embed_tokens(chunk[None]).cpu()
            for chunk in torch.tensor(tokens, device=device).split(CHUNK)
        ]
        for tokens in samples
    ]
    token_weights = weigh_tokens(config=config, samples=samples)
    fits, strengths = [], []

    with terminal_progress() as progress:
        bar = progress.add_task("replaying", total=len(layers) * sum(map(len, samples)))
        for start in range(0, len(layers), LAYERS_PER_PASS):
            stop = min(start + LAYERS_PER_PASS, len(layers))
            decoder.layers = layers[start:stop]
            # Mask construction requires a full attention entry even for linear attention.
            decoder.config.layer_types = [*layer_types[start:stop], "full_attention"]
            recorders = [ContributionFit(mlp=layer.mlp) for layer in decoder.layers]
            progress.update(bar, description=f"replaying layers {start + 1}-{stop}/{len(layers)}")
            for chunks, weights in zip(conversations, token_weights, strict=True):
                for recorder in recorders:
                    recorder.token_weights = iter(weights.split(CHUNK))
                cache = DynamicCache(config=decoder.config)
                for position, chunk in enumerate(chunks):
                    output = decoder(inputs_embeds=chunk.to(device), cache=cache, use_cache=True)
                    chunks[position] = output.last_hidden_state.cpu()
                    progress.advance(bar, len(recorders) * chunk.shape[1])
            fits += [recorder.finish() for recorder in recorders]
            strengths += [recorder.strengths.cpu() for recorder in recorders]
            del recorder, recorders  # free the GPU memory before the next pass

    for index, attention in enumerate(attentions):
        attention.layer_idx = index
    decoder.layers, decoder.config.layer_types, decoder.norm = layers, layer_types, norm
    logger.info("replayed all %d layers", len(layers))
    return fits, strengths
