from src.evaluation import run_benchmark_suite
from src.inference import log_activations, serve
from src.utils import parse_args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    with serve(args.model) as model:
        if args.log_activations:
            log_activations(model, out_dir="data/activations")
        run_benchmark_suite(percentage=args.percentage, model=args.model)


if __name__ == "__main__":
    main()
