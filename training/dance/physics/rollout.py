"""The motor model every rollout goes through: torque limits, torque-speed curve, shared budgets."""

from dataclasses import dataclass

import numpy as np

from .plant import PAIRS, URDF_SPEED


@dataclass(frozen=True)
class Drive:
    period: float = 0.002
    delay_ticks: int = 1
    lag: float = 0.003
    noise: float = 1.0
    seed: int = 309
    settle: float = 0.5
    hold: float = 1.0
    envelope: bool = True
    paired: bool = True
    preview: int = 2
    estimator: str = "odometry"


def bounded(torque, rates, limits, drive):
    """A conservative torque-speed proxy, including a shared two-axis budget."""
    cap = limits
    if drive.envelope:
        cap = cap * np.maximum(1.0 - np.abs(rates) / URDF_SPEED, 0.0)
    u = np.clip(torque, -cap, cap)
    if drive.paired:
        for a, b in PAIRS:
            used = abs(u[a]) / max(1.0e-8, cap[a]) + abs(u[b]) / max(1.0e-8, cap[b])
            if used > 1.0:
                u[a] /= used
                u[b] /= used
    return u
