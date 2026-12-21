import hashlib
import json
import os
import shutil
from dataclasses import asdict
from pathlib import Path

import torch

from moe.evaluate import Evaluator
from moe.layer import Adapter, Moe
from moe.samples import Samples
from shared import MoeConfig
from utils.log import logger


def fingerprint(*, moe: Moe, samples: Samples) -> str:
    settings = asdict(moe.config)
    for name in ("log", "data", "calibration_run"):
        del settings[name]
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode())
    digest.update(os.environ["COMMIT"].encode())
    for shard in sorted(Path(moe.config.model).glob("*.safetensors")):
        stat = shard.stat()
        digest.update(f"{shard.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    digest.update(torch.stack(moe.assignments).long().cpu().numpy().tobytes())
    for split in (samples.train, samples.validation, samples.test):
        digest.update(json.dumps(split).encode())
    return digest.hexdigest()


def save(*, path: Path, value: object) -> None:
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def checkpoint(*, evaluator: Evaluator, adapters: list[Adapter], key: str) -> None:
    directory = evaluator.moe.config.data
    # Invalidate the previous marker only once the new weights are ready to publish.
    pending = directory / "pending.pt"
    torch.save([adapter.state_dict() for adapter in adapters], pending)
    marker = directory / "resume.pt"
    marker.unlink(missing_ok=True)
    pending.replace(directory / "adapters.pt")
    save(
        path=marker,
        value={
            "key": key,
            "active": [adapter.active for adapter in adapters],
            "steps": evaluator.steps,
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
    )


def load_adapters(*, config: MoeConfig) -> list[Adapter]:
    states = torch.load(
        config.data / "adapters.pt", map_location="cpu", mmap=True, weights_only=True
    )
    adapters = []
    for state in states:
        experts, hidden = state["router.weight"].shape
        rank, neurons = state["down.weight"].shape
        with torch.device("meta"):
            adapter = Adapter(hidden=hidden, neurons=neurons, experts=experts)
            adapter.set_rank(rank=rank)
        adapter.load_state_dict(state, assign=True)
        adapters.append(adapter.requires_grad_(requires_grad=False))
    return adapters


def restore(*, evaluator: Evaluator, key: str) -> list[Adapter] | None:
    moe = evaluator.moe
    config = moe.config
    for marker in sorted(config.data.parent.glob("*/resume.pt"), reverse=True):
        state = torch.load(marker, weights_only=True, map_location="cpu")
        previous = marker.parent
        if (
            state["key"] != key
            or len(state["cuda"]) != torch.cuda.device_count()
            or not (previous / "adapters.pt").is_file()
        ):
            continue
        logger.info("resuming %s from %s", list(state["steps"]), previous)
        for name in ("adapters.pt", "mtp.pt"):
            if (previous / name).is_file():
                (config.data / name).hardlink_to(previous / name)
        for name in ("sensitivity.json", "validation.json", "context.json"):
            source = config.log.parent / previous.name / name
            if source.is_file():
                shutil.copyfile(source, config.log / name)
        for width in config.quant_bits:
            source = previous / "gsq" / str(width)
            manifest = source / "complete.json"
            if manifest.is_file() and json.loads(manifest.read_text()) == shards(directory=source):
                shutil.copytree(source, config.data / "gsq" / str(width), copy_function=os.link)
        adapters = load_adapters(config=config)
        for layer, adapter, active in zip(moe.layers, adapters, state["active"], strict=True):
            adapter.active = active
            adapter.to(layer.decoder.mlp.down_proj.weight.device)
        evaluator.steps = state["steps"]
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state_all(state["cuda"])
        (config.data / "resume.pt").hardlink_to(marker)
        return adapters
    return None


def shards(*, directory: Path) -> dict[str, int]:
    return {path.name: path.stat().st_size for path in directory.glob("*.safetensors")}
