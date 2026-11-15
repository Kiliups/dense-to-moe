from pathlib import Path

from rich import box
from rich.console import Console
from rich.table import Table

from moe.calibration.calibration import Calibration
from moe.calibration.clustering import choose_experts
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

    # The large outputs go to data, so logs stays small enough to sync.
    data_dir = Path("data") / store.run_dir.relative_to("logs")
    data_dir.mkdir(parents=True)
    logger.info("replaying %s with %s", store.run_dir, store.model)
    replay = replay_run(
        model=store.model,
        log_dir=store.run_dir / "logs",
        out_dir=data_dir,
        contribution_threshold=calibration.config.contribution_threshold,
        activation_tokens=calibration.config.activation_tokens,
        shared_threshold=calibration.config.shared_threshold,
    )
    table = Table("Layer", "Neurons", "Mean active/token", "Shared", box=box.MARKDOWN)
    for layer in range(len(replay.shared_neuron_ids)):
        table.add_row(
            str(layer),
            str(replay.neurons_per_layer),
            f"{replay.mean_active_neurons[layer]:.1f}",
            str(len(replay.shared_neuron_ids[layer])),
        )
    # Recorded, so the log dir keeps the same Markdown table as the console.
    console = Console(record=True)
    console.print(table)
    console.save_text(str(store.run_dir / "logs" / "experts.md"))

    logger.info("clustering the routed neurons of %s", replay.neurons_path)
    num_experts, experts_per_token, active_neurons = choose_experts(
        neurons_path=replay.neurons_path,
        path=data_dir / "experts.json",
        shared_neuron_ids=replay.shared_neuron_ids,
        neurons_per_layer=replay.neurons_per_layer,
        candidates=calibration.config.expert_candidates,
        coverage=calibration.config.expert_coverage,
    )
    layers = len(replay.shared_neuron_ids)
    active_params = replay.non_ffn_params + replay.params_per_neuron * active_neurons * layers
    logger.info(
        "chose %d experts with %d per token active which means %.0f active neurons per token and layer, %.1fB active",
        num_experts,
        experts_per_token,
        active_neurons,
        active_params / 1e9,
    )


if __name__ == "__main__":
    main()
