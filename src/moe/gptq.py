from contextlib import ExitStack
from functools import partial

import torch
from transformers import PreTrainedModel

from moe.model import run_decoder
from moe.samples import Sample
from shared.config import INT4_GROUP_SIZE

WINDOWS = 256
WINDOW = 2048
BLOCK = 128
DAMPING = 0.01


def embed_windows(*, model: PreTrainedModel, samples: list[Sample]) -> list[torch.Tensor]:
    windows = [
        tokens[start : start + WINDOW]
        for _, tokens, _ in samples
        for start in range(0, len(tokens), WINDOW)
    ]
    return [
        model.model.embed_tokens(torch.tensor([window], device=model.device)).cpu()
        for window in windows[:WINDOWS]
    ]


def replay(
    *, decoder: torch.nn.Module, windows: list[torch.Tensor], rotary: torch.nn.Module
) -> list[torch.Tensor]:
    device = decoder.mlp.down_proj.weight.device
    return [
        run_decoder(decoder=decoder, hidden=window.to(device), rotary=rotary).cpu()
        for window in windows
    ]


def collect_hessians(
    *,
    decoder: torch.nn.Module,
    linears: dict[str, torch.nn.Linear],
    windows: list[torch.Tensor],
    rotary: torch.nn.Module,
) -> dict[str, torch.Tensor]:
    hessians = {}
    with ExitStack() as stack:
        for name, linear in linears.items():
            size = linear.in_features
            hessians[name] = torch.zeros(size, size, device=linear.weight.device)
            stack.enter_context(linear.register_forward_hook(partial(_accumulate, hessians[name])))
        replay(decoder=decoder, windows=windows, rotary=rotary)
    return hessians


def _accumulate(  # noqa: PLR0917
    hessian: torch.Tensor, _: torch.nn.Module, inputs: tuple[torch.Tensor], __: torch.Tensor
) -> None:
    rows = inputs[0][0].float()
    hessian.addmm_(rows.T, rows)


def gptq(*, weight: torch.Tensor, scale: torch.Tensor, hessian: torch.Tensor) -> None:
    """Round the weight to INT4 in place, moving each column's error onto the later columns."""
    diagonal = hessian.diagonal()
    order = diagonal.argsort(descending=True)
    diagonal += DAMPING * diagonal.mean()
    factor = torch.linalg.cholesky(hessian[order][:, order])
    inverse = torch.linalg.cholesky(torch.cholesky_inverse(factor), upper=True)
    columns = weight.float()[:, order]
    scales = scale.float().repeat_interleave(INT4_GROUP_SIZE, dim=1)[:, order]
    for start in range(0, len(order), BLOCK):
        end = start + BLOCK
        errors = torch.empty_like(columns[:, start:end])
        for index in range(start, start + errors.shape[1]):
            column, column_scale = columns[:, index], scales[:, index]
            rounded = (column / column_scale).round().clamp(-8, 7) * column_scale
            error = (column - rounded) / inverse[index, index]
            columns[:, index:end] -= error.outer(inverse[index, index:end])
            columns[:, index] = rounded
            errors[:, index - start] = error
        columns[:, end:] -= errors @ inverse[start:end, end:]
    weight[:, order] = columns.to(weight.dtype)
