"""
VISOR simulation-bridge interface + reusable Earth-Moon comm-link emulator.

Standard library only (no NumPy / rclpy needed), so importing this module can
never break the standalone ``python visor.py`` run.

``SimBridge`` is the seam between the Phase 1 MuJoCo sandbox (``visor.py``)
and external stacks:

* ``visor_modules.bridges.ros2_bridge.Ros2Bridge``  - SpaceTeamsROS / ROS 2 topics
* ``visor_modules.bridges.stp_bridge.StpBridge``    - Space Teams PRO (Unreal / Chaos) adapter

All payloads are plain ``dict`` objects whose telemetry keys are exactly the 43
SCHEMA.md Section 2.1-2.3 columns, so the same analysis scripts work for every
backend.
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from visor_modules.comms import LatencyCommChannel
from visor_modules.state import CommsStatus

# SCHEMA.md Sections 2.1 / 2.2 / 2.3 (verbatim order; mirrored from visor.py)
SCHEMA_ROLLOUT_COLUMNS: Tuple[str, ...] = (
    "timestamp", "rtt_ms", "x", "y", "z", "roll", "pitch", "yaw",
    "vx", "vy", "wz", "u_v_cmd", "u_w_cmd", "track_err_v",
    "imu_ax", "imu_ay", "imu_az", "imu_wx", "imu_wy", "imu_wz",
    "terrain_pitch", "terrain_roll", "wheel_slip", "wheel_torque",
    "motor_current", "motor_temp",
    "hitch_angle", "trailer_x", "trailer_y", "trailer_yaw",
    "boom_yaw", "boom_pitch", "cable_length", "payload_x", "payload_y",
    "payload_z", "sway_x", "sway_y", "sway_vx", "sway_vy", "hoist_tension",
    "hoist_current", "hoist_temp",
)


def schema_row(row: Dict[str, Any]) -> Dict[str, float]:
    """Project an arbitrary telemetry dict onto the 43 SCHEMA.md columns (0.0 fill)."""
    return {c: float(row.get(c, 0.0)) for c in SCHEMA_ROLLOUT_COLUMNS}


class SimBridge(ABC):
    """
    Abstract VISOR <-> external-stack bridge.

    ``visor.py`` calls, per 10 Hz SCHEMA sample:
        publish_telemetry(row_dict, t)           # 43 SCHEMA.md columns
        publish_overlay_summary(overlay_dict, t) # docking gate / sway / bed-fit digest
    and once per 20 ms control frame:
        poll_commands(t) -> list of command dicts:
            {"type": "cmd_vel",   "v": m/s, "w": rad/s}
            {"type": "crane_cmd", "slew": rad/s, "luff": rad/s, "hoist": m/s, "latch": bool?}
            {"type": "stop"}
    ``get_comms_status(t)`` exposes the emulated link health.
    """

    name = "base"

    def __init__(self, uplink: Optional[LatencyCommChannel] = None,
                 downlink: Optional[LatencyCommChannel] = None):
        # Default: transparent links (the MuJoCo CommandDelayBuffer already
        # injects operator latency); pass channels to emulate it on the bridge.
        self.uplink = uplink or LatencyCommChannel(rtt_s=0.0)
        self.downlink = downlink or LatencyCommChannel(rtt_s=0.0)

    @abstractmethod
    def publish_telemetry(self, row: Dict[str, Any], t: float = 0.0) -> None: ...

    @abstractmethod
    def poll_commands(self, t: float = 0.0) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def publish_overlay_summary(self, overlay: Dict[str, Any], t: float = 0.0) -> None: ...

    def get_comms_status(self, t: float = 0.0) -> Dict[str, Any]:
        return {
            "bridge": self.name,
            "uplink": self.uplink.status(t).as_dict(),
            "downlink": self.downlink.status(t).as_dict(),
        }

    def close(self) -> None:
        pass


class NullBridge(SimBridge):
    """Default ``--bridge none``: no I/O at all."""

    name = "none"

    def publish_telemetry(self, row, t=0.0):
        pass

    def poll_commands(self, t=0.0):
        return []

    def publish_overlay_summary(self, overlay, t=0.0):
        pass


class LoopbackBridge(SimBridge):
    """
    In-process test bridge: telemetry goes through the emulated downlink into
    ``received``; tests inject commands with ``inject(t, cmd)`` (via uplink).
    """

    name = "loopback"

    def __init__(self, **channel_kw):
        super().__init__(LatencyCommChannel(**channel_kw), LatencyCommChannel(**channel_kw))
        self.received: List[Dict[str, Any]] = []
        self.overlays: List[Dict[str, Any]] = []

    def inject(self, t: float, cmd: Dict[str, Any]) -> None:
        self.uplink.send(t, cmd)

    def publish_telemetry(self, row, t=0.0):
        self.downlink.send(t, ("telemetry", schema_row(row)))
        for kind, payload in self.downlink.receive(t):
            (self.received if kind == "telemetry" else self.overlays).append(payload)

    def publish_overlay_summary(self, overlay, t=0.0):
        self.downlink.send(t, ("overlay", dict(overlay)))

    def poll_commands(self, t=0.0):
        return list(self.uplink.receive(t))
