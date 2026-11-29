import sys

from accelerate import init_empty_weights
from rich.console import Console
from rich.progress import track
from transformers import AutoConfig, AutoModelForCausalLM

from moe.calibration import Calibration
from moe.cluster import cluster
from moe.error import log_router_error
from moe.layer import ROUTER_HIDDEN
from moe.replay import calibration_log, replay
from moe.report import save_adapters, save_experts, save_metrics
from moe.tune import tune
from shared import MoeConfig, load_config
from utils.log import logger


def main() -> None:
    config = load_config(config=MoeConfig)
    _log_active_parameters(config=config)
    # --resume replays the latest calibration of any GPU.
    if "--resume" not in sys.argv:
        Calibration(config=config).execute()
    elif not calibration_log(config=config):
        sys.exit("--resume found no calibration")
    logger.info("replay")
    profiles = replay(config=config)
    logger.info("clustering")
    # The progress bar goes to the terminal only, not into console.log.
    layers = track(
        profiles, description="clustering", console=Console(file=sys.__stderr__), transient=True
    )
    assignments = [
        cluster(profiles=profiles, quantiles=quantiles, config=config)
        for profiles, quantiles in layers
    ]
    save_experts(assignments=assignments, config=config)
    logger.info("router error")
    router_error = log_router_error(assignments=assignments, config=config)
    logger.info("tuning")
    adapters = tune(assignments=assignments, config=config)
    save_adapters(adapters=adapters, config=config)
    logger.info("tuned router error")
    tuned_error = log_router_error(assignments=assignments, config=config, adapters=adapters)
    save_metrics(router_error=router_error, tuned_error=tuned_error, config=config)


def _log_active_parameters(*, config: MoeConfig) -> None:
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(config.model))
    total = sum(parameter.numel() for parameter in model.parameters())
    layers = model.model.layers
    mlp = layers[0].mlp
    hidden, neurons = mlp.down_proj.out_features, mlp.down_proj.in_features
    per_neuron = sum(parameter.numel() for parameter in mlp.parameters()) // neurons
    inactive = config.expert_width * (config.experts - config.active_experts)
    router = (hidden + ROUTER_HIDDEN) * config.experts + hidden * ROUTER_HIDDEN
    active = total - len(layers) * (inactive * per_neuron - router)
    logger.info(
        f"active parameters: {active / 1e9:.2f}B of {total / 1e9:.2f}B ({active / total:.0%})"
    )


if __name__ == "__main__":
    main()
