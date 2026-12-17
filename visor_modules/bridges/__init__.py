"""
Optional VISOR integration bridges (``python visor.py --bridge none|ros2|stp``).

Lives under ``visor_modules/bridges/`` so STP tools can import the adapters
without loading MuJoCo. JSON wire-contract examples for Space Teams PRO are in
``visor_modules/bridges/schemas/``.

Importing this package needs only the Python standard library; ROS 2
(``rclpy``) is imported lazily by ``Ros2Bridge`` and only when requested.
"""

from __future__ import annotations

from typing import Optional

from .base import (
    SCHEMA_ROLLOUT_COLUMNS,
    LatencyCommChannel,
    LoopbackBridge,
    NullBridge,
    SimBridge,
    schema_row,
)

__all__ = [
    "SCHEMA_ROLLOUT_COLUMNS", "LatencyCommChannel", "LoopbackBridge", "NullBridge",
    "SimBridge", "create_bridge", "schema_row",
]


def create_bridge(kind: str = "none", endpoint: Optional[str] = None, seed: int = 0, **opts) -> SimBridge:
    """
    Factory used by ``visor.py``. Raises on unavailable transports (caller falls back).
    ``opts`` are transport options (``stp``: ``host`` / ``port`` / ``cmd_port``); other kinds ignore them.
    """
    kind = (kind or "none").lower()
    if kind == "none":
        return NullBridge()
    if kind == "loopback":
        return LoopbackBridge(seed=seed)
    if kind == "ros2":
        from .ros2_bridge import Ros2Bridge
        return Ros2Bridge()
    if kind == "stp":
        from .stp_bridge import StpBridge
        return StpBridge(endpoint=endpoint, **opts)
    raise ValueError(f"unknown bridge {kind!r} (expected none | ros2 | stp)")
