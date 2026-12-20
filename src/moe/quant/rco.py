from pathlib import Path

import torch
from common import get_layer_param_counts  # RCO's, on the path from the Dockerfile
from compressed_tensors import PackedQuantizationCompressor
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from grouping import build_layer_groups, parse_group_spec
from metrics import compute_reference_log_probs
from safetensors import safe_open
from safetensors.torch import load_file
from search.quant import InterpolatedModel, optimize_projected_gumbel, round_with_budget_dp

from moe.quant.layer import Routing, merge
from moe.shared import Adapter, load_model
from shared import MoeConfig

# RCO's recipe, from its scripts/run_search_quant.sh.
SEARCH_LENGTH = 2048
STEPS = 200
LEARNING_RATE = 0.1
TAU_MIN = 0.01
GUMBEL_SAMPLES = 4
SEED = 42
# Of each layer, the tensors vLLM fuses share a width: q, k and v, in_proj_qkv and in_proj_z, and
# the MLP's, which hold the experts that vLLM's MoE kernel takes at one width.
GROUPS = "mlp. q_proj,k_proj,v_proj in_proj_qkv,in_proj_z"


def search(
    *,
    assignments: list[torch.Tensor],
    adapters: list[Adapter],
    config: MoeConfig,
    database: "Database",
    sequences: torch.Tensor,
) -> dict[str, int]:
    """Pick every group's width of the GSQ runs with RCO, which keeps the average
    at quant_target_bits while it lowers the quantized MoE's KL divergence to the float MoE's."""
    torch.manual_seed(SEED)
    model = load_model(config=config)
    model.requires_grad_(requires_grad=False)
    model.config.use_cache = False
    for layer, assignment, adapter in zip(model.model.layers, assignments, adapters, strict=True):
        merge(mlp=layer.mlp, assignment=assignment, adapter=adapter, experts=config.experts)
        Routing(mlp=layer.mlp, router=adapter.router, config=config)
    reference = compute_reference_log_probs(model, sequences, 1)
    names = list(database.files)
    counts = get_layer_param_counts(model, names)
    groups = build_layer_groups(names, parse_group_spec(GROUPS))
    # Training mode, since only it recomputes the layers, whose weights the deltas make up.
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    # The deltas of every width to the widest stay on the CPU, since they don't fit on one GPU.
    interpolated = InterpolatedModel(
        model, database, config.quant_bits, names, groups, counts, cpu_deltas=True
    )
    interpolated.setup()
    interpolated.init_alpha_from_sensitivity(config.quant_target_bits)
    probabilities, _ = optimize_projected_gumbel(
        interpolated,
        sequences,
        config.quant_target_bits,
        n_steps=STEPS,
        lr=LEARNING_RATE,
        tau_min=TAU_MIN,
        n_gumbel_samples=GUMBEL_SAMPLES,
        batch_size=1,
        batches_per_step=1,
        ref_log_probs=reference,
    )
    interpolated.cleanup()
    return round_with_budget_dp(
        probabilities, counts, config.quant_bits, config.quant_target_bits, groups
    )


class Database:
    """The part of RCO's WeightStore its search reads, over GSQ's files at every width."""

    def __init__(self, *, directory: Path, widths: list[int]) -> None:
        self._directory = directory
        self._current: str | None = None
        self._shards: dict[int, dict[str, torch.Tensor]] = {}
        self.files = {}  # of every quantized tensor by its name in the model
        for path in (directory / str(widths[0])).glob("*.safetensors"):
            with safe_open(path, "pt") as file:
                for key in file.keys():  # noqa: SIM118
                    if key.endswith(".weight_packed"):
                        base = key.removesuffix(".weight_packed")
                        self.files[base.replace(".language_model", "")] = (path.name, base)

    def get_layer_weight(self, name: str, bitwidth: int) -> torch.Tensor:  # noqa: PLR0917
        file_name, base = self.files[name]
        # RCO visits every width of each projection in turn. Map each shard just once.
        if self._current != file_name:
            self._shards.clear()
            self._current = file_name
        if bitwidth not in self._shards:
            self._shards[bitwidth] = load_file(self._directory / str(bitwidth) / file_name)
        shard = self._shards[bitwidth]
        packed = {
            part: shard[f"{base}.{part}"]
            for part in ("weight_packed", "weight_scale", "weight_shape")
        }
        columns, groups = int(packed["weight_shape"][1]), packed["weight_scale"].shape[1]
        args = QuantizationArgs(num_bits=bitwidth, strategy="group", group_size=columns // groups)
        scheme = QuantizationScheme(targets=["Linear"], weights=args)
        return PackedQuantizationCompressor.decompress(packed, scheme)["weight"]
