"""
VISOR simulation-bridge interface + reusable Earth-Moon comm-link emulator.

Standard library only (no NumPy / rclpy needed), so importing this module can
never break the standalone ``python visor.py`` run.

``SimBridge`` is the seam between the Phase 1 MuJoCo sandbox (``visor.py``)
and external stacks:

* ``bridges.ros2_bridge.Ros2Bridge``  - SpaceTeamsROS / ROS 2 topics
* ``bridges.stp_bridge.StpBridge``    - Space Teams PRO (Unreal / Chaos) adapter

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


@dataclass
class CommsStatus:
    """Snapshot of the emulated link (published on ``/visor/comms_status``)."""

    rtt_s: float
    jitter_s: float
    drop_prob: float
    blackout: bool
    blackout_remaining_s: float
    sent: int
    delivered: int
    dropped: int
    queued: int

    def as_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class LatencyCommChannel:
    """
    One-directional delayed link (uplink *or* downlink) with RTT, jitter,
    stochastic packet drop and Poisson comm blackouts.

    * Each message is delivered ``rtt_s / 2 + N(0, jitter_s)`` after send
      (clamped >= 0, FIFO order preserved, like an in-order DTN / CCSDS link).
    * ``drop_prob`` drops individual packets; during a blackout every packet is lost.
    * Blackouts start as a Poisson process (``blackout_rate_hz``) and last
      ``blackout_mean_s`` on average (exponential), mimicking relay handovers /
      lunar south-pole terrain masking.

    Deterministic for a given ``seed`` (reproducible trials).
    RTT range follows SCHEMA.md Section 1: 0 - 8 s.
    """

    RTT_MAX_S = 8.0

    def __init__(
        self,
        rtt_s: float = 2.6,
        jitter_s: float = 0.0,
        drop_prob: float = 0.0,
        blackout_rate_hz: float = 0.0,
        blackout_mean_s: float = 3.0,
        seed: int = 0,
    ):
        self.rng = random.Random(seed)
        self.rtt_s = 0.0
        self.set_rtt(rtt_s)
        self.jitter_s = max(0.0, float(jitter_s))
        self.drop_prob = min(max(float(drop_prob), 0.0), 1.0)
        self.blackout_rate_hz = max(0.0, float(blackout_rate_hz))
        self.blackout_mean_s = max(1e-3, float(blackout_mean_s))
        self._queue: List[Tuple[float, int, Any]] = []
        self._seq = itertools.count()
        self._last_delivery = -math.inf
        self._blackout_until = -math.inf
        self._last_t: Optional[float] = None
        self.sent = self.delivered = self.dropped = 0

    def set_rtt(self, rtt_s: float) -> None:
        self.rtt_s = min(max(float(rtt_s), 0.0), self.RTT_MAX_S)

    def _advance_blackouts(self, t: float) -> None:
        if self._last_t is None:
            self._last_t = t
            return
        dt = max(0.0, t - self._last_t)
        self._last_t = t
        if self.blackout_rate_hz <= 0.0 or t < self._blackout_until:
            return
        if self.rng.random() < 1.0 - math.exp(-self.blackout_rate_hz * dt):
            self._blackout_until = t + self.rng.expovariate(1.0 / self.blackout_mean_s)

    def in_blackout(self, t: float) -> bool:
        return t < self._blackout_until

    def send(self, t: float, msg: Any) -> bool:
        """Queue ``msg`` at sim time ``t``; returns False if it was dropped."""
        self._advance_blackouts(t)
        self.sent += 1
        if self.in_blackout(t) or self.rng.random() < self.drop_prob:
            self.dropped += 1
            return False
        delay = 0.5 * self.rtt_s
        if self.jitter_s > 0.0:
            delay = max(0.0, delay + self.rng.gauss(0.0, self.jitter_s))
        t_arr = max(t + delay, self._last_delivery)  # in-order delivery
        self._last_delivery = t_arr
        heapq.heappush(self._queue, (t_arr, next(self._seq), msg))
        return True

    def receive(self, t: float) -> List[Any]:
        """All messages whose arrival time is <= ``t`` (in send order)."""
        self._advance_blackouts(t)
        out = []
        while self._queue and self._queue[0][0] <= t + 1e-9:
            out.append(heapq.heappop(self._queue)[2])
        self.delivered += len(out)
        return out

    def status(self, t: float) -> CommsStatus:
        return CommsStatus(
            rtt_s=self.rtt_s, jitter_s=self.jitter_s, drop_prob=self.drop_prob,
            blackout=self.in_blackout(t),
            blackout_remaining_s=max(0.0, self._blackout_until - t),
            sent=self.sent, delivered=self.delivered, dropped=self.dropped, queued=len(self._queue),
        )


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
