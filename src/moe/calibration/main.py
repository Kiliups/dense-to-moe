import json
from dataclasses import asdict
from pathlib import Path

from moe.calibration.calibration import Calibration
from moe.calibration.capture import capture_run
from shared.store import Backend
from shared.utils import Config, logger, prepare_run

# Each GPU gets its own calibration, since its profile sets the server's settings.
CALIBRATION_DIR = Path("data/calibration")


def main() -> None:
    store = prepare_run(config=Config.CALIBRATION)
    # Points at the finished calibration run and its server settings, so a rerun only captures.
    run_file = CALIBRATION_DIR / store.gpu.value / "run.json"
    if run_file.exists():
        logger.info("reusing calibration: %s", run_file)
    else:
        # Replay needs a Transformers checkpoint, which only the vLLM backend serves.
        if store.backend is not Backend.VLLM:
            raise SystemExit("calibration needs the vllm backend")
        Calibration().execute()
        run_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = run_file.with_suffix(".tmp")
        # The capture replays with the settings the server ran with, not the current config.
        temporary.write_text(json.dumps(asdict(store), default=str))
        temporary.replace(run_file)

    run = json.loads(run_file.read_text())
    out_dir = run_file.parent / "captures"
    logger.info("capturing %s with %s", run["run_dir"], run["model"])
    captured = capture_run(
        model=run["model"],
        kv=run["kv"],
        context=run["context"],
        run_dir=Path(run["run_dir"]) / "logs",
        out_dir=out_dir,
    )
    logger.info("captures: %d in %s", captured, out_dir)
    if not captured:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
