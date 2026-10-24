import argparse
import tomllib
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the model benchmark suite.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("config.toml"),
        help="TOML configuration file",
    )
    args = parser.parse_args(argv)
    try:
        with args.config.open("rb") as file:
            config = tomllib.load(file)
    except (OSError, ValueError) as error:
        parser.error(f"could not load {args.config}: {error}")

    args.model = config.get("model")
    args.percentage = config.get("percentage")
    args.log_activations = config.get("log_activations", False)
    if not isinstance(args.model, str) or not args.model.strip():
        parser.error("model must be a non-empty string")
    if type(args.percentage) is not int or not 1 <= args.percentage <= 100:
        parser.error("percentage must be an integer between 1 and 100")
    return args
