from moe.a_calibration import Calibration
from shared import MoeConfig, load_config


def main() -> None:
    config = load_config(config=MoeConfig)
    Calibration(config=config).execute()


if __name__ == "__main__":
    main()
