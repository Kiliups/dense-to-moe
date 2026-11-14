from moe.calibration.calibration import Calibration
from moe.calibration.replay import replay_run
from shared.store import Backend
from shared.utils import Config, logger, prepare_run


def main() -> None:
    store = prepare_run(config=Config.CALIBRATION)
    # Replay needs a Transformers checkpoint, which only the vLLM backend serves.
    if store.backend is not Backend.VLLM:
        raise SystemExit("calibration needs the vllm backend")
    calibration = Calibration()
    calibration.execute()

    logger.info("replaying %s with %s", store.run_dir, store.model)
    replay_run(
        model=store.model,
        log_dir=store.run_dir / "logs",
        out_dir=store.run_dir,
        contribution_threshold=calibration.config.contribution_threshold,
        activation_tokens=calibration.config.activation_tokens,
        shared_threshold=calibration.config.shared_threshold,
    )


if __name__ == "__main__":
    main()
