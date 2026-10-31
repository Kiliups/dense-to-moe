import tomllib
from pathlib import Path

from src.moe import log_activations
from src.shared.utils import console, log_status


def main() -> None:
    model = tomllib.loads(Path("config.toml").read_text())["model"]
    run_dir = max(Path("logs/runs").iterdir())
    out_dir = Path("data/activations") / run_dir.name
    console.rule("[bold]MoEfication")
    log_status(f"Replaying {run_dir}")
    count = log_activations(model, run_dir, out_dir)
    console.print(f"Activation captures: {count} in {out_dir}")


if __name__ == "__main__":
    main()
