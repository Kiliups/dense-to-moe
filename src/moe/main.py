import sys
from functools import partial
from typing import Any

from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM

from moe.calibration import Calibration
from moe.cluster import cluster
from moe.error import log_error
from moe.replay import replay
from moe.report import load_experts, save_adapters, save_experts, save_metrics
from moe.shared import calibration_log, load_model
from moe.training import tune
from shared import MoeConfig, load_config
from utils.log import logger


def main() -> None:
    config = load_config(config=MoeConfig)
    _log_active_parameters(config=config)
    # --resume replays the latest calibration of any GPU, --resume-experts also takes the latest
    # experts of any GPU instead of the replay and the clustering.
    experts = "--resume-experts" in sys.argv
    if "--resume" not in sys.argv and not experts:
        Calibration(config=config).execute()
    elif not calibration_log(config=config):
        sys.exit("--resume found no calibration")
    if experts:
        assignments = load_experts(config=config)
    else:
        logger.info("replay")
        profiles = replay(config=config)
        logger.info("clustering")
        assignments = cluster(layers=profiles, config=config)
        del profiles
    save_experts(assignments=assignments, config=config)
    model = load_model(config=config)
    errors: dict[str, dict[str, Any]] = {}
    measure = partial(log_error, model=model, assignments=assignments, config=config, errors=errors)
    measure(step="perfect router")
    logger.info("tuning")
    adapters = tune(model=model, assignments=assignments, config=config, measure=measure)
    save_adapters(adapters=adapters, config=config)
    save_metrics(errors=errors, config=config)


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
    router = (hidden + 1) * config.experts
    active = total - len(layers) * (inactive * per_neuron - router)
    logger.info(
        f"active parameters: {active / 1e9:.2f}B of {total / 1e9:.2f}B ({active / total:.0%})"
    )


if __name__ == "__main__":
    main()
