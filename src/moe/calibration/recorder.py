from functools import partial

import numpy as np
import torch
from transformers import DynamicCache, PreTrainedModel

from moe.calibration.model import unpack_weight
from shared.store import GPU, get_store
from shared.utils import logger

TOP_LOGPROBS = 32
# Kept neurons are the fewest whose squared contribution reaches a coverage of the layer total.
COVERAGES = (0.8, 0.9, 0.95)
# Bounds the peak memory of the contribution sort and the full-vocabulary logits.
CHUNK_TOKENS = {GPU.H100: 4096, GPU.V100: 1024}


class Recorder:
    def __init__(self, *, llm: PreTrainedModel) -> None:
        self.llm = llm
        modules = [m for name, m in llm.named_modules() if name.endswith("mlp.down_proj")]
        # A neuron's contribution is its activation times the norm of its down_proj column.
        self.norms = [unpack_weight(module=m).norm(dim=0, dtype=torch.float32) for m in modules]
        # Per layer, on the GPU: tokens, |activation| of all and kept neurons, kept per coverage.
        self.stats = torch.zeros(len(modules), 3 + len(COVERAGES), device="cuda")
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
        abs_sums = [activation.abs().sum(), activation.gather(1, order)[kept].abs().sum()]
        self.stats[layer, :3] += torch.stack([total.new_tensor(len(total)), *abs_sums])
        self.stats[layer, 3:] += counts.sum(dim=1)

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

    def log_summary(self) -> None:
        tokens, all_abs, kept_abs, *kept = self.stats.T.cpu()
        if not tokens.sum():  # Resumed or failed samples leave nothing to summarize.
            return
        width = len(self.norms[0])
        # Mean over layers of the kept neurons per token, for each coverage.
        means = [round((layer_kept / tokens).mean().item()) for layer_kept in kept]
        logger.info("kept neurons per token at coverages %s: %s of %d", COVERAGES, means, width)
        neurons, stored = tokens.sum() * width, kept[-1].sum()
        dropped = (all_abs.sum() - kept_abs.sum()) / (neurons - stored)
        message = "mean |activation|: all %.4f, kept %.4f, dropped %.4f"
        logger.info(message, all_abs.sum() / neurons, kept_abs.sum() / stored, dropped)
