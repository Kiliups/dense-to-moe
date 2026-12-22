import torch

from moe.a_calibration import Calibration
from moe.b_replay import compute_layer_grams
from moe.c_clustering import find_experts
from moe.utils import SampleSplit, load_model, load_samples
from shared import MoeConfig, load_config


def main() -> None:
    config = load_config(config=MoeConfig)
    Calibration(config=config).execute()
    samples = load_samples(config=config, inspect_dir=config.log / "inspect")
    model = load_model(config=config)
    grams = compute_layer_grams(model=model, samples=samples[SampleSplit.TRAIN])
    experts = find_experts(grams=grams, config=config)
    torch.save(experts.short(), config.log / "experts.pt")


if __name__ == "__main__":
    main()
