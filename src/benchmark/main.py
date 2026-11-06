from benchmark.benchmark import Benchmark
from shared.utils import Config, prepare_run


def main() -> None:
    prepare_run(config=Config.BENCHMARK)
    Benchmark().execute()


if __name__ == "__main__":
    main()
