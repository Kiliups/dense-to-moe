import time
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import torch

from benchmark import Benchmark
from moe.a_calibration import Calibration
from moe.b_replay import cluster_neurons
from moe.c_clustering import shuffle_experts
from moe.d_router import JointRouter, Router, create_routers, train_routers
from moe.e_distill import distill
from moe.error import Evaluator, create_perfect_routers, measure_unrestricted
from moe.f_mtp import tune_mtp
from moe.g_export import export, quantize
from moe.utils import (
    STAGE_RESULTS,
    SampleSplit,
    Stage,
    latest_export,
    load_model,
    load_samples,
    log_active_parameters,
    reuse_results,
)
from shared import BenchmarkConfig, MoeConfig, load_config
from shared.architecture import QWEN
from utils.log import log_to, log_total_time, logger


def main() -> None:
    started = time.monotonic()
    parser = ArgumentParser()
    parser.add_argument("--resume", type=Stage, choices=list(Stage), help="last stage to reuse")
    resume: Stage | None = parser.parse_args().resume

    config = load_config(config=MoeConfig)
    log_active_parameters(config=config)
    if resume == Stage.EXPORT:
        run = latest_export(config=config)
    else:
        run = config.data.name
        # Exit the conversion process to release its entire CUDA context before vLLM starts.
        with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
            pool.submit(_convert, config=config, started=started, resume=resume).result()

    if not config.benchmark_samples:
        return
    benchmark = load_config(
        config=BenchmarkConfig,
        model=f"{config.gpu.value}/{run}",
        samples=config.benchmark_samples,
        draft=config.draft,
        draft_model=config.draft_model,
    )
    Benchmark(config=benchmark).execute()
    log_total_time(started=started, stage="benchmark")


def _convert(*, config: MoeConfig, started: float, resume: Stage | None) -> None:
    log_to(path=config.log / "console.log")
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
        experts = cluster_neurons(model=model, samples=train, config=config)
        torch.save(experts.short(), experts_path)
    evaluator = Evaluator(model=model, samples=test, config=config)
    for name, groups in (
        ("Random experts", shuffle_experts(experts=experts)),
        ("Perfect router", experts),
    ):
        perfect = create_perfect_routers(model=model, experts=groups, config=config)
        evaluator.measure(name=name, mlps=perfect)
    measure_unrestricted(evaluator=evaluator, perfect=perfect, config=config)

    kind = JointRouter if config.joint_routers else Router
    routers = create_routers(model=model, experts=experts, config=config, kind=kind)
    routers_path = config.log / STAGE_RESULTS[Stage.ROUTERS]
    if routers_path.exists():
        states = torch.load(routers_path, map_location="cpu")
        for router, state in zip(routers, states, strict=True):
            router.load_state_dict(state, strict=False)
    else:
        train_routers(model=model, routers=routers, samples=samples, config=config)
        states = [{"weight": router.weight, "experts": router.experts} for router in routers]
        torch.save(states, routers_path)
    final_experts = torch.stack([router.experts.cpu() for router in routers])
    moved = final_experts != experts
    if config.joint_routers:
        logger.info("joint training moved %.1f%% of all neurons", 100 * moved.float().mean().item())
    if moved.any():
        perfect = create_perfect_routers(model=model, experts=final_experts, config=config)
        evaluator.measure(name="Perfect router final clusters", mlps=perfect)
    evaluator.measure(name="Learned router", mlps=routers)

    mlps = distill(model=model, routers=routers, samples=samples, config=config)
    evaluator.measure(name="Distilled", mlps=mlps)

    mtp = None
    if config.architecture is QWEN:
        mtp = tune_mtp(model=model, mlps=mlps, samples=train, config=config)
        log_total_time(started=started, stage="MTP tuning")
    quantize(model=model, mlps=mlps, samples=samples[SampleSplit.VALIDATION])
    evaluator.measure(name="INT4", mlps=mlps)
    export(model=model, mlps=mlps, mtp=mtp, config=config)
    log_total_time(started=started, stage="export")


if __name__ == "__main__":
    main()
