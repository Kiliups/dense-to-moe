import torch

from moe.shared import Adapter, Router
from shared import MoeConfig


def merge(
    *, mlp: torch.nn.Module, assignment: torch.Tensor, adapter: Adapter, experts: int
) -> None:
    """Fold the adapter's corrections, which are linear in the MLP's input and activations, into
    the MLP's weights, and order its neurons by expert with the shared ones last, so the MLP holds
    the MoE's experts one after another."""
    gate, up, down = (
        mlp.get_submodule(name).weight for name in ("gate_proj", "up_proj", "down_proj")
    )
    adapter.to(down.device)  # already there after tuning
    assignment = assignment.to(down.device)
    with torch.no_grad():
        gate_float, up_float = gate.float(), up.float()
        down_float = down.float() + adapter.scale * adapter.up.weight @ adapter.down.weight
        if adapter.shared:
            shared = (assignment < 0).nonzero(as_tuple=True)[0]
            trunk = adapter.shared_scale * adapter.shared_in.weight
            gate_float[shared] += adapter.shared_gate.weight @ trunk
            up_float[shared] += adapter.shared_up.weight @ trunk
        order = (assignment % (experts + 1)).argsort(stable=True)
        gate.copy_(gate_float[order])
        up.copy_(up_float[order])
        down.copy_(down_float[:, order])


class Routing:
    """Keeps of a merged MLP's activations only the shared and the chosen experts', unweighted as
    in the MoE, with the router fixed."""

    def __init__(self, *, mlp: torch.nn.Module, router: Router, config: MoeConfig) -> None:
        self._router = router
        self._experts = config.experts
        self._width = config.expert_width
        self._active = config.active_experts
        self._inputs = torch.empty(0)
        mlp.register_forward_pre_hook(self._stash)
        mlp.get_submodule("down_proj").register_forward_pre_hook(self._mask)

    def _stash(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        self._inputs = inputs[0]

    def _mask(  # noqa: PLR0917
        self, _: torch.nn.Module, inputs: tuple[torch.Tensor]
    ) -> tuple[torch.Tensor]:
        with torch.no_grad():
            chosen = self._router(self._inputs.float()).topk(self._active).indices
            kept = torch.zeros(*chosen.shape[:-1], self._experts, device=chosen.device)
            kept = kept.scatter(-1, chosen, 1.0).to(inputs[0].dtype)
        width = self._experts * self._width
        routed, shared = inputs[0][..., :width], inputs[0][..., width:]
        routed = routed.unflatten(-1, (self._experts, self._width)) * kept[..., None]
        return (torch.cat([routed.flatten(-2), shared], dim=-1),)
