import sys

from moe.calibration import Calibration
from moe.replay import replay
from shared import MoeConfig, load_config


def main() -> None:
    config = load_config(config=MoeConfig)
    # --resume replays the latest calibration in the log dir, if there is one.
    if "--resume" not in sys.argv or not any(config.log.parent.glob("*/inspect")):
        Calibration(config=config).execute()
    graph = replay(config=config)


if __name__ == "__main__":
    main()
