import sys

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig

from moe.calibration import Calibration
from moe.dflash import tune_dflash
from moe.evaluate import Evaluator
from moe.experts import find_experts, load_experts, save_experts
from moe.export import export, export_muse
from moe.layer import Moe
from moe.model import load_model, model_class
from moe.mtp import tune_mtp
from moe.quant.quantize import quantize
from moe.samples import split_samples
from moe.tune import tune
from shared import MoeConfig, load_config
from utils.log import logger


def main() -> None:
    config = load_config(config=MoeConfig)
    (config.log / "model_type").write_text(config.model_type)
    _log_active_parameters(config=config)
    resume_experts = "--resume-experts" in sys.argv
    if not (config.calibration_run or resume_experts or "--resume" in sys.argv):
        Calibration(config=config).execute()
    samples = split_samples(config=config)
    assignments = load_experts(config=config) if resume_experts else None
    model = load_model(config=config)
    if assignments is None:
        assignments = find_experts(model=model, samples=samples.train, config=config)
    save_experts(assignments=assignments, config=config)
    moe = Moe(model=model, assignments=assignments, config=config)
    evaluator = Evaluator(moe=moe, samples=samples.test)
    evaluator.measure(step="perfect router")
    logger.info("tuning")
    adapters = tune(moe=moe, samples=samples, evaluator=evaluator)
    torch.save([adapter.state_dict() for adapter in adapters], config.data / "adapters.pt")
    evaluator.save()
    if config.is_muse:
        if config.draft_train_tokens:
            logger.info("tuning DFlash")
            tune_dflash(moe=moe, adapters=adapters, samples=samples.train)
        export_muse(moe=moe, adapters=adapters)
    elif config.quant_epochs > 0:
        logger.info("tuning MTP")
        mtp = tune_mtp(moe=moe, adapters=adapters, samples=samples.train)
        del model, moe, evaluator  # GSQ and RCO load their own copies of the model.
        logger.info("quantizing")
        quantize(assignments=assignments, adapters=adapters, samples=samples, config=config)
        logger.info("exporting to vLLM")
        export(adapters=adapters, mtp=mtp, config=config)


def _log_active_parameters(*, config: MoeConfig) -> None:
    with init_empty_weights():
        model = model_class(config=config).from_config(AutoConfig.from_pretrained(config.model))
    decoder = model.get_decoder()
    total = sum(parameter.numel() for parameter in decoder.parameters())
    total += model.lm_head.weight.numel()
    layers = decoder.layers
    mlp = layers[0].mlp
    hidden, neurons = mlp.down_proj.out_features, mlp.down_proj.in_features
    if config.experts * config.expert_width > neurons:
        sys.exit(f"experts * expert_width exceeds the layer's {neurons} neurons")
    per_neuron = sum(parameter.numel() for parameter in mlp.parameters()) // neurons
    inactive = config.expert_width * (config.experts - config.active_experts)
    router = hidden * config.experts
    active = total - len(layers) * (inactive * per_neuron - router)
    logger.info(
        f"active parameters: {active / 1e9:.2f}B of {total / 1e9:.2f}B ({active / total:.0%})"
    )


if __name__ == "__main__":
    main()
