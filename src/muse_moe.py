"""Run vLLM with a Muse Glimmer MoE, because it only has the dense model."""

from dataclasses import replace

from vllm import ModelRegistry
from vllm.config import VllmConfig
from vllm.entrypoints.cli.main import main
from vllm.model_executor.models.muse_glimmer import MuseGlimmerForCausalLM
from vllm.model_executor.models.qwen3_next import Qwen3NextModel, Qwen3NextSparseMoeBlock


class MuseGlimmerMoe(MuseGlimmerForCausalLM):
    hf_to_vllm_mapper = replace(
        MuseGlimmerForCausalLM.hf_to_vllm_mapper,
        orig_to_new_stacked=Qwen3NextModel.hf_to_vllm_mapper.orig_to_new_stacked,
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for index, layer in enumerate(self.model.layers):
            layer.mlp = Qwen3NextSparseMoeBlock(vllm_config, prefix=f"model.layers.{index}.mlp")


# vLLM's worker processes import this module again, so they know the model too.
ModelRegistry.register_model("MuseGlimmerMoeForConditionalGeneration", MuseGlimmerMoe)

if __name__ == "__main__":
    main()
