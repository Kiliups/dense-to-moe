import torch

from moe.a_calibration import Calibration
from moe.b_replay import compute_layer_grams
from moe.c_clustering import find_experts
from moe.d_error import Evaluator
from moe.e_router import create_routers, train_routers
from moe.utils import SampleSplit, load_model, load_samples
from shared import MoeConfig, load_config


def main() -> None:
    config = load_config(config=MoeConfig)
    Calibration(config=config).execute()
    samples = load_samples(config=config, inspect_dir=config.log / "inspect")
    train, test = samples[SampleSplit.TRAIN], samples[SampleSplit.TEST]
    model = load_model(config=config)

    grams = compute_layer_grams(model=model, samples=train)
    experts = find_experts(grams=grams, config=config)
    torch.save(experts.short(), config.log / "experts.pt")
    evaluator = Evaluator(model=model, experts=experts, samples=test, config=config)
    evaluator.measure()

    routers = create_routers(model=model, experts=experts, config=config)
    train_routers(model=model, routers=routers, samples=train, config=config)
    weights = torch.nn.ParameterList(router.weight for router in routers)
    torch.save(weights.state_dict(), config.log / "routers.pt")
    evaluator.measure(routers=routers)


if __name__ == "__main__":
    main()
