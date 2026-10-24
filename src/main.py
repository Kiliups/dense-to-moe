from src.evaluation import run_benchmark_suite
from src.inference import log_activations, serve
from src.ui import show_config, show_info, show_step
from src.utils import parse_args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    show_config(args.model, args.percentage, args.log_activations)
    show_info("Starting inference server ...")

    with serve(args.model) as model:
        show_step("Inference server ready")
        if args.log_activations:
            log_activations(model, out_dir="data/activations")
            show_step("Activation logging enabled")
        run_benchmark_suite(percentage=args.percentage, model=args.model)

    show_step("Pipeline finished")


if __name__ == "__main__":
    from rich.traceback import install

    install(show_locals=False)
    main()
