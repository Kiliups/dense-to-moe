from copy import copy

from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeSparseMoeBlock


class MuseGlimmerMoeConfig(MuseGlimmerConfig):
    model_type = "muse_glimmer_moe"


class MuseGlimmerMoeForConditionalGeneration(MuseGlimmerForConditionalGeneration):
    config_class = MuseGlimmerMoeConfig

    def __init__(self, config: MuseGlimmerMoeConfig) -> None:  # noqa: PLR0917
        super().__init__(config)
        text = config.text_config
        for layer, active in zip(self.get_decoder().layers, text.layer_top_k, strict=True):
            block = copy(text)
            block.num_experts_per_tok = active
            layer.mlp = Qwen3_5MoeSparseMoeBlock(block)
