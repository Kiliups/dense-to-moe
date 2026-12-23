from argparse import ArgumentParser

import torch

from moe.a_calibration import Calibration
from moe.b_replay import compute_layer_grams
from moe.c_clustering import find_experts
from moe.d_router import create_routers, train_routers
from moe.error import Evaluator
from moe.utils import STAGE_RESULTS, SampleSplit, Stage, load_model, load_samples, reuse_results
from shared import MoeConfig, load_config


def main() -> None:
    parser = ArgumentParser()
    parser.add_argument("--resume", type=Stage, choices=list(Stage), help="last stage to reuse")
    resume: Stage | None = parser.parse_args().resume

    config = load_config(config=MoeConfig)
    if resume:
        reuse_results(log=config.log, stage=resume)
    else:
        Calibration(config=config).execute()
    samples = load_samples(config=config, inspect_dir=config.log / STAGE_RESULTS[Stage.CALIBRATION])
    train, test = samples[SampleSplit.TRAIN], samples[SampleSplit.TEST]
    model = load_model(config=config)

    experts_path = config.log / STAGE_RESULTS[Stage.EXPERTS]
    if experts_path.exists():
        experts = torch.load(experts_path).long()
    else:
        grams = compute_layer_grams(model=model, samples=train, config=config)
        experts = find_experts(grams=grams, config=config)
        torch.save(experts.short(), experts_path)
    evaluator = Evaluator(model=model, experts=experts, samples=test, config=config)
    evaluator.measure()

    routers = create_routers(model=model, experts=experts, config=config)
    weights = torch.nn.ParameterList(router.weight for router in routers)
    routers_path = config.log / STAGE_RESULTS[Stage.ROUTERS]
    if routers_path.exists():
        weights.load_state_dict(torch.load(routers_path, map_location="cpu"))
    else:
        train_routers(model=model, routers=routers, samples=samples, config=config)
        torch.save(weights.state_dict(), routers_path)
    evaluator.measure(routers=routers)


if __name__ == "__main__":
    main()
