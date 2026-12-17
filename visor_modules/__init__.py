"""
VISOR core package.

Importing ``visor_modules`` (or config / state / dynamics / comms /
affordances / logging_io / bridges) must not load ``mujoco`` or ``glfw``.
The MuJoCo sandbox lives in ``visor_modules.mujoco_sim`` and is imported only
by ``visor.py``.
"""

from __future__ import annotations

from .config import G_LUNAR, LUNAR_GRAVITY, ROLLOUT_COLUMNS, TRIAL_COLUMNS
from .state import CommsStatus, CraneState, OverlayBundle, RoverState, TrailerState

__all__ = [
    "G_LUNAR",
    "LUNAR_GRAVITY",
    "ROLLOUT_COLUMNS",
    "TRIAL_COLUMNS",
    "CommsStatus",
    "CraneState",
    "OverlayBundle",
    "RoverState",
    "TrailerState",
]
