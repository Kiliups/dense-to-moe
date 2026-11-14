from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rich.console import Console
from rich.table import Table
from transformers import DynamicCache, PreTrainedModel

from moe.calibration.model import unpack_weight
from shared.store import GPU, get_store

TOP_LOGPROBS = 32
# Kept neurons are the fewest whose squared contribution reaches a coverage of the layer total.
COVERAGES = (0.6, 0.7, 0.8, 0.9, 0.95)
# Bounds the peak memory of the contribution sort and the full-vocabulary logits.
CHUNK_TOKENS = {GPU.H100: 4096, GPU.V100: 1024, GPU.A100: 2048}
SHARED_SIZES = (256, 512, 1024, 2048)  # Candidate shared expert widths.


class Recorder:
    def __init__(self, *, llm: PreTrainedModel) -> None:
        self.llm = llm
        modules = [m for name, m in llm.named_modules() if name.endswith("mlp.down_proj")]
        # A neuron's contribution is its activation times the norm of its down_proj column.
        self.norms = [unpack_weight(module=m).norm(dim=0, dtype=torch.float32) for m in modules]
        # Per layer, on the GPU: tokens, |activation| of all neurons, kept neurons and their
        # |activation| per coverage. Float64, since the sums over a run outgrow float32.
        size = 2 + 2 * len(COVERAGES)
        self.stats = torch.zeros(len(modules), size, dtype=torch.float64, device="cuda")
        # Per layer and neuron, its share of each token's contribution and its |activation|, summed.
        shape = (len(modules), len(self.norms[0]))
        self.share = torch.zeros(shape, dtype=torch.float64, device="cuda")
        self.neuron_abs = torch.zeros(shape, dtype=torch.float64, device="cuda")
        self.keep = torch.zeros(0, dtype=torch.bool)  # Tokens of the running chunk to record.
        # Per layer, the chunks recorded during the running replay.
        self._indices: list[list[np.ndarray]] = []
        self._counts: list[list[np.ndarray]] = []
        for layer, module in enumerate(modules):
            module.register_forward_pre_hook(partial(self._record, layer))

    # PyTorch calls hooks with positional arguments.
    def _record(self, layer: int, _module: torch.nn.Module, args: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        activation = args[0][0][self.keep].float()
        power = (activation * self.norms[layer]).square()
        total = power.sum(dim=1, keepdim=True)
        if not total.isfinite().all():
            raise FloatingPointError(f"layer {layer} activations are not finite")
        sorted_power, order = power.sort(dim=1, descending=True)
        cumulative = sorted_power.cumsum(dim=1)
        counts = torch.stack([(cumulative < c * total).sum(dim=1) + 1 for c in COVERAGES])
        kept = torch.arange(power.shape[1], device=power.device) < counts[-1].unsqueeze(1)
        # Moved to the CPU per chunk, since a whole sample does not fit on the GPU.
        self._indices[layer].append(order[kept].cpu().numpy().astype(np.uint16))
        self._counts[layer].append(counts.cpu().numpy().astype(np.uint16))
        # Kept neurons are a prefix of the order, so their |activation| sum is a cumsum entry.
        magnitude = activation.abs()
        abs_sums = magnitude.gather(1, order).cumsum(dim=1)
        kept_abs = abs_sums.gather(1, (counts - 1).T).sum(dim=0)
        sums = torch.stack([total.new_tensor(len(total)), abs_sums[:, -1].sum()])
        self.stats[layer] += torch.cat([sums, counts.sum(dim=1), kept_abs])
        self.share[layer] += (power / total).sum(dim=0)
        self.neuron_abs[layer] += magnitude.sum(dim=0)

    def replay(
        self, *, tokens: list[int], cache: DynamicCache | None, mask: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Run the tokens chunk by chunk and keep all top log-probs and masked tokens' neurons."""
        torch.cuda.empty_cache()
        self._indices, self._counts = [[] for _ in self.norms], [[] for _ in self.norms]
        values, indices = [], []
        chunk = CHUNK_TOKENS[get_store().gpu]
        with torch.inference_mode():
            for start in range(0, len(tokens), chunk):
                part = slice(start, start + chunk)
                self.keep = torch.from_numpy(mask[part]).cuda()
                ids = torch.tensor([tokens[part]], device="cuda")
                output = self.llm(input_ids=ids, past_key_values=cache, use_cache=True)
                cache = output.past_key_values
                top = output.logits[0].float().log_softmax(dim=-1).topk(TOP_LOGPROBS)
                values.append(top.values.half().cpu().numpy())
                indices.append(top.indices.cpu().numpy().astype(np.uint32))
        layers = [np.concatenate(chunks) for chunks in self._indices]
        return {
            "logprob_values": np.concatenate(values),
            "logprob_indices": np.concatenate(indices),
            # Kept neurons of each active token, most contributing first, so lower coverages are
            # prefixes. Layer l's entries are active_indices[offsets[l]:offsets[l + 1]].
            "active_indices": np.concatenate(layers),
            "active_layer_offsets": np.cumsum([0, *map(len, layers)], dtype=np.int64),
            # [coverages, layers, active tokens] kept neurons per token; stored ones use the last.
            "active_counts": np.stack([np.concatenate(c, axis=1) for c in self._counts], axis=1),
        }

    def log_summary(self, *, path: Path) -> None:
        """Print a table of the kept neurons and their mean |activation| and save it as Markdown."""
        tokens, all_abs, *stats = self.stats.T.cpu()
        if not tokens.sum():  # Resumed or failed samples leave nothing to summarize.
            return
        width, n, total = len(self.norms[0]), len(COVERAGES), tokens.sum()
        neurons, all_abs = total * width, all_abs.sum()
        # Per row: name, coverage, kept neurons per token and in total, and their |activation|.
        rows: list[tuple[Any, ...]] = [
            ("per token", c, (kept / tokens).mean(), kept.sum(), kept_abs.sum())
            for c, kept, kept_abs in zip(COVERAGES, stats[:n], stats[n:], strict=True)
        ]
        # A shared expert of s neurons holds the s with the largest summed contribution share.
        share, order = self.share.cpu().sort(dim=1, descending=True)
        # Mean over layers of the coverage, and the summed |activation|, of the top s neurons.
        coverage = (share.cumsum(dim=1) / tokens.unsqueeze(1)).mean(dim=0)
        top_abs = self.neuron_abs.cpu().gather(1, order).cumsum(dim=1).sum(dim=0)
        rows += [
            (f"top {s:,}", coverage[s - 1], s, s * total, top_abs[s - 1]) for s in SHARED_SIZES
        ]
        rows.append(("all", 1, width, neurons, all_abs))
        columns = ["Neurons", "Coverage", "Per token", "Kept", "Mean |act| kept"]
        columns.append("Mean |act| dropped")
        table = Table(*columns, title="Kept neurons")
        lines = [columns, ["---"] * len(columns)]
        for name, coverage, per_token, kept, kept_abs in rows:
            dropped = f"{(all_abs - kept_abs) / (neurons - kept):.4f}" if kept < neurons else ""
            cells = [name, f"{coverage:.1%}", f"{per_token:,.0f}/{width:,}", f"{kept:,.0f}"]
            cells += [f"{kept_abs / kept:.4f}", dropped]
            table.add_row(*cells)
            lines.append(cells)
        Console().print(table)
        markdown = "".join(f"| {' | '.join(cells)} |\n" for cells in lines)
        # Markdown cells escape the pipes of "|act|".
        path.write_text(markdown.replace("|act|", "\\|act\\|"))
