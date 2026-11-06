from moe.calibration.calibration import Calibration
from shared.utils import Config, prepare_run


def main() -> None:
    prepare_run(config=Config.CALIBRATION)
    Calibration().execute()


if __name__ == "__main__":
    main()
