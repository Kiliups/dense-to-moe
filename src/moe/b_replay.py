from collections.abc import Iterator

import torch
from torch.nn.functional import normalize
from transformers import DynamicCache, PreTrainedModel

from utils.log import terminal_progress

CHUNK = 2048


class ContributionGram:
    def __init__(self, *, projection: torch.nn.Linear) -> None:
        width = projection.in_features
        self.gram = projection.weight.new_zeros(width, width, dtype=torch.float32)

    def record(  # noqa: PLR0917
        self, projection: torch.nn.Linear, inputs: tuple[torch.Tensor], output: torch.Tensor
    ) -> None:
        # Project each neuron's contribution onto the direction of the MLP output.
        activations = inputs[0][0]
        direction = normalize(output[0].float(), dim=-1).to(activations.dtype)
        contributions = activations.float() * (direction @ projection.weight).float()
        self.gram.addmm_(contributions.T, contributions)


@torch.inference_mode()
def compute_layer_grams(
    *, model: PreTrainedModel, samples: list[list[int]]
) -> Iterator[torch.Tensor]:
    decoder = model.model
    device = decoder.device
    layers, layer_types, norm = decoder.layers, decoder.config.layer_types, decoder.norm
    # The next layer needs the unnormalized residual stream.
    decoder.norm = torch.nn.Identity()
    # cuDNN attention allocates memory outside PyTorch's allocator as the cache grows.
    torch.backends.cuda.enable_cudnn_sdp(False)  # noqa: FBT003
    conversations = [
        [
            decoder.embed_tokens(chunk[None]).cpu()
            for chunk in torch.tensor(tokens, device=device).split(CHUNK)
        ]
        for tokens in samples
    ]

    for index, layer in enumerate(layers):
        decoder.layers = torch.nn.ModuleList([layer])
        # Mask construction requires a full attention entry even for linear attention.
        decoder.config.layer_types = [layer_types[index], "full_attention"]
        attention = getattr(layer, "linear_attn", None) or layer.self_attn
        attention.layer_idx = 0

        projection = layer.mlp.down_proj
        contributions = ContributionGram(projection=projection)
        with (
            projection.register_forward_hook(contributions.record),
            terminal_progress() as progress,
        ):
            bar = progress.add_task(
                f"layer {index + 1}/{len(layers)}", total=sum(map(len, samples))
            )
            for chunks in conversations:
                cache = DynamicCache(config=decoder.config)
                for position, chunk in enumerate(chunks):
                    output = decoder(
                        inputs_embeds=chunk.to(device), past_key_values=cache, use_cache=True
                    )
                    chunks[position] = output.last_hidden_state.cpu()
                    progress.advance(bar, chunk.shape[1])
        attention.layer_idx = index
        yield contributions.gram

    decoder.layers, decoder.config.layer_types, decoder.norm = layers, layer_types, norm
