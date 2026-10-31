import logging
import os
import tomllib
from pathlib import Path

from rich.markdown import Markdown

from src.benchmark import Benchmark, prepare_benchmarks, run_benchmark_suite, summarize
from src.shared import ServerConfig, download_model, gpu_profile, serve
from src.shared.utils import console, create_run_dir, log_status, show_table, tee_output


def main() -> None:
    config = tomllib.loads(Path("config.toml").read_text())
    model = config["model"]
    run_dir = create_run_dir()
    tee_output(run_dir / "pipeline.log")
    os.environ["INSPECT_SUBPROCESS_REDIRECT_TO_LOGGER"] = "1"
    docker_logger = logging.getLogger("inspect_ai.util._subprocess")
    docker_logger.propagate = False
    docker_logger.addHandler(logging.FileHandler(run_dir / "docker.log"))
    profile = gpu_profile(config["server"])
    server = ServerConfig(**config["server"][profile])
    console.rule("[bold]Benchmark")
    show_table(
        "Config",
        {
            "Model": model,
            "Sample size": f"{config['percentage']}%",
            "GPU profile": profile.upper(),
        },
    )
    log_status(f"Run directory: {run_dir}")

    benchmarks = tuple(
        benchmark
        for benchmark in Benchmark
        if benchmark is not Benchmark.JOB_BENCH or os.environ.get("JUDGE_API_KEY")
    )
    files = download_model(model, server.quant)
    prepared = prepare_benchmarks(config["percentage"], benchmarks)
    with serve(files, model, run_dir / "llama-server.log", server):
        results = run_benchmark_suite(model, server.slots, server.context, run_dir, prepared)
    summary = summarize(run_dir.name, config, results)
    (run_dir / "summary.md").write_text(summary)
    console.print(Markdown(summary))


if __name__ == "__main__":
    main()
