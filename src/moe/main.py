from moe.calibration import Calibration
from moe.replay import replay
from shared import MoeConfig, load_config


def main() -> None:
    config = load_config(config=MoeConfig)
    Calibration(config=config).execute()
    graph = replay(config=config)


if __name__ == "__main__":
    main()
