from shared import MoeConfig

STEPS = 3  # powers of two compared below and above config.active_experts


def active_steps(*, config: MoeConfig, powers: int = STEPS) -> list[int]:
    steps = (int(config.active_experts * 2.0**step) for step in range(-powers, powers + 1))
    return [active for active in steps if 1 <= active <= config.experts]
