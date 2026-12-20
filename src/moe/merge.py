import torch

from moe.layer import Adapter, route
from shared import MoeConfig


def merge(
    *, mlp: torch.nn.Module, assignment: torch.Tensor, adapter: Adapter, experts: int
) -> None:
    gate, up, down = mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
    adapter.to(down.device)
    order = (assignment.to(down.device) % (experts + 1)).argsort(stable=True)
    with torch.no_grad():
        trunk = adapter.experts_scale * adapter.experts_in.weight
        corrected_gate = gate.float() + adapter.experts_gate.weight @ trunk
        corrected_up = up.float() + adapter.experts_up.weight @ trunk
        corrected_down = down.float() + adapter.scale * adapter.up.weight @ adapter.down.weight
        gate.copy_(corrected_gate[order])
        up.copy_(corrected_up[order])
        down.copy_(corrected_down[:, order])


class Routing:
    def __init__(self, *, mlp: torch.nn.Module, router: torch.nn.Linear, config: MoeConfig) -> None:
        self._router = router
        self._experts = config.experts
        self._width = config.expert_width
        self._active = config.active_experts
        self._inputs = torch.empty(0)
        mlp.register_forward_pre_hook(self._stash_inputs)
        mlp.down_proj.register_forward_pre_hook(self._weigh_experts)

    def _stash_inputs(self, _: torch.nn.Module, inputs: tuple[torch.Tensor]) -> None:  # noqa: PLR0917
        self._inputs = inputs[0]

    def _weigh_experts(  # noqa: PLR0917
        self, _: torch.nn.Module, inputs: tuple[torch.Tensor]
    ) -> tuple[torch.Tensor]:
        with torch.no_grad():
            _, weights = route(scores=self._router(self._inputs.float()), active=self._active)
            weights = weights.to(inputs[0].dtype)
        self._inputs = torch.empty(0)
        routed_width = self._experts * self._width
        routed, shared = inputs[0][..., :routed_width], inputs[0][..., routed_width:]
        routed = routed.unflatten(-1, (self._experts, self._width)) * weights[..., None]
        return (torch.cat([routed.flatten(-2), shared], dim=-1),)
