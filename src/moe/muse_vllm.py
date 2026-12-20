from copy import copy
from dataclasses import replace

from vllm.config import VllmConfig
from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM
from vllm.model_executor.models.qwen3_moe import Qwen3MoeModel, Qwen3MoeSparseMoeBlock
from vllm.model_executor.models.utils import maybe_prefix


class MuseGlimmerMoeForCausalLM(MuseGlimmerForCausalLM):
    # Stack the shared projections only. RoutedExperts loads individual expert shards.
    hf_to_vllm_mapper = replace(
        MuseGlimmerForCausalLM.hf_to_vllm_mapper,
        orig_to_new_stacked=Qwen3MoeModel.hf_to_vllm_mapper.orig_to_new_stacked,
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        block = copy(vllm_config)
        block.model_config = copy(vllm_config.model_config)
        for i in range(self.model.start_layer, self.model.end_layer):
            text = copy(self.text_config)
            text.num_experts_per_tok = text.layer_top_k[i]
            block.model_config.hf_text_config = text
            self.model.layers[i].mlp = Qwen3MoeSparseMoeBlock(
                block, prefix=maybe_prefix(prefix, f"model.layers.{i}.mlp")
            )
