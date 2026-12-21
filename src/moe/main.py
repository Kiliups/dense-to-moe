import gc
import sys

import torch
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM

from benchmark import Benchmark
from moe.calibration import Calibration
from moe.checkpoint import save
from moe.evaluate import Evaluator
from moe.experts import find_experts, load_experts, save_experts
from moe.export import export
from moe.layer import Moe
from moe.model import load_model
from moe.mtp import tune_mtp
from moe.samples import split_samples
from moe.tune import tune
from shared import BenchmarkConfig, MoeConfig, load_config
from utils.log import logger


def main() -> None:
    config = load_config(config=MoeConfig)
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
    logger.info("tuning")
    adapters = tune(moe=moe, samples=samples, evaluator=evaluator, resume=resume_experts)
    evaluator.save()
    if config.quantize:
        path = config.data / "mtp.pt"
        if path.is_file():
            mtp = torch.load(path, map_location="cpu", weights_only=True)
        else:
            logger.info("tuning MTP")
            mtp = tune_mtp(moe=moe, adapters=adapters, samples=samples.train)
            save(path=path, value=mtp)
        logger.info("quantizing and exporting to vLLM")
        evaluator.cache_reference()
        export(moe=moe, adapters=adapters, mtp=mtp, samples=samples.train)
        evaluator.measure_int4()
        evaluator.save()
        if config.benchmark_samples:
            del model, moe, evaluator, adapters  # vLLM needs their GPU memory.
            gc.collect()
            torch.cuda.empty_cache()
            benchmark = load_config(
                config=BenchmarkConfig,
                model=str(config.data / "model"),
                samples=config.benchmark_samples,
            )
            Benchmark(config=benchmark).execute()


def _log_active_parameters(*, config: MoeConfig) -> None:
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(config.model))
    total = sum(parameter.numel() for parameter in model.parameters())
    layers = model.model.layers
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
