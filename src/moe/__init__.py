def register() -> None:
    from vllm import ModelRegistry  # noqa: PLC0415

    ModelRegistry.register_model(
        "MuseGlimmerMoeForConditionalGeneration", "moe.muse_vllm:MuseGlimmerMoeForCausalLM"
    )
