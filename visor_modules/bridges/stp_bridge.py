"""
Space Teams PRO (Unreal Engine 5 / Chaos Physics) adapter stub.

Transport: newline-free JSON datagrams over UDP (``--bridge stp
--bridge-endpoint HOST:PORT``). Without an endpoint the bridge runs in
*dry-run* mode: messages are converted and kept in a ring buffer (no sockets),
so the default run never opens a network connection. A ROS 2 transport is
available through ``visor_modules.bridges.ros2_bridge`` (SpaceTeamsROS) instead.

Coordinate / unit transforms
----------------------------
VISOR / SCHEMA.md : right-handed ENU world, +X east, +Y north, +Z up, meters, radians,
                    yaw CCW-positive about +Z.
Unreal Engine     : left-handed, +X forward, +Y right, +Z up, centimeters, degrees,
                    FRotator(Pitch, Yaw, Roll) with Yaw clockwise-positive seen from above.

    ue.x  =  100 * enu.x                ue.yaw   = -deg(enu.yaw)
    ue.y  = -100 * enu.y   (mirror Y)   ue.pitch = -deg(enu.pitch)   (ZYX nose-up sign)
    ue.z  =  100 * enu.z                ue.roll  =  deg(enu.roll)
    velocities: same as positions (cm/s); yaw rates: -deg/s.

``enu_to_ue`` / ``ue_to_enu`` implement this and are exact inverses.

Crane hoist mapping (Chaos)
---------------------------
MuJoCo spatial tendon ``hoist_cable`` (boom_tip -> hook_eye) with a pull-only
position servo (kp 40 kN/m, kv 1.8 kN*s/m, force <= 0)  ->
    * ``UCableComponent``             : rendered rope, CableLength = 100 * cable_length (cm),
                                        NumSegments ~ 16 (matches VISOR's sag rendering)
    * ``UPhysicsConstraintComponent`` : boom-tip <-> hook constraint with
                                        LinearLimit (Limited, Limit = 100 * cable_length),
                                        soft limit stiffness = kp, damping = kv,
                                        angular swing free (spherical pendulum)
    * hook latch (weld ``hook_latch``) : second constraint hook <-> module, all axes
                                        Locked; ``latch=False`` -> BreakConstraint()
Boom slew / luff servos (kp 15000 / 25000, damping 3300 / 5000) map to
``UPhysicsConstraintComponent`` angular drives (SetAngularOrientationDrive).
Trailer ball hitch: yaw +/-1.15 rad, pitch +/-0.35 rad -> Swing1/Swing2 limits.
"""

from __future__ import annotations

import json
import math
import socket
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple

from .base import LatencyCommChannel, SimBridge, schema_row

CM = 100.0


def enu_to_ue(x: float, y: float, z: float) -> Tuple[float, float, float]:
    return CM * x, -CM * y, CM * z


def ue_to_enu(x: float, y: float, z: float) -> Tuple[float, float, float]:
    return x / CM, -y / CM, z / CM


def enu_rot_to_ue(roll: float, pitch: float, yaw: float) -> Tuple[float, float, float]:
    """(roll, pitch, yaw) rad ENU -> UE FRotator (Pitch, Yaw, Roll) degrees."""
    return -math.degrees(pitch), -math.degrees(yaw), math.degrees(roll)


def ue_rot_to_enu(pitch_deg: float, yaw_deg: float, roll_deg: float) -> Tuple[float, float, float]:
    return math.radians(roll_deg), -math.radians(pitch_deg), -math.radians(yaw_deg)


def telemetry_to_ue(row: Dict[str, Any]) -> Dict[str, Any]:
    """SCHEMA row -> UE-frame message (cm / deg / left-handed). Unmapped columns pass through."""
    r = schema_row(row)
    out: Dict[str, Any] = dict(r)
    for (xk, yk, zk) in (("x", "y", "z"), ("payload_x", "payload_y", "payload_z")):
        out[xk], out[yk], out[zk] = enu_to_ue(r[xk], r[yk], r[zk])
    out["trailer_x"], out["trailer_y"], _ = enu_to_ue(r["trailer_x"], r["trailer_y"], 0.0)
    p, yw, rl = enu_rot_to_ue(r["roll"], r["pitch"], r["yaw"])
    out.update(roll=rl, pitch=p, yaw=yw)
    for k in ("trailer_yaw", "boom_yaw", "hitch_angle"):
        out[k] = -math.degrees(r[k])
    out["boom_pitch"] = math.degrees(r["boom_pitch"])
    out["cable_length"] = CM * r["cable_length"]
    out["vx"], out["vy"] = CM * r["vx"], -CM * r["vy"]
    out["wz"] = -math.degrees(r["wz"])
    out["_frame"] = "UE_LH_cm_deg"
    return out


class StpBridge(SimBridge):
    """JSON/UDP (or dry-run) adapter towards a Space Teams PRO session."""

    name = "stp"

    def __init__(self, endpoint: Optional[str] = None,
                 uplink: Optional[LatencyCommChannel] = None,
                 downlink: Optional[LatencyCommChannel] = None,
                 listen_port: Optional[int] = None):
        super().__init__(uplink, downlink)
        self.endpoint: Optional[Tuple[str, int]] = None
        self.sock: Optional[socket.socket] = None
        self.sent_log: Deque[Dict[str, Any]] = deque(maxlen=200)  # dry-run inspection
        if endpoint:
            host, _, port = endpoint.rpartition(":")
            self.endpoint = (host or "127.0.0.1", int(port))
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setblocking(False)
            if listen_port:
                self.sock.bind(("0.0.0.0", int(listen_port)))

    @property
    def dry_run(self) -> bool:
        return self.sock is None

    def _emit(self, kind: str, payload: Dict[str, Any], t: float) -> None:
        msg = {"type": kind, "t": round(t, 4), "data": payload}
        self.sent_log.append(msg)
        if self.sock is not None and self.endpoint is not None:
            try:
                self.sock.sendto(json.dumps(msg, separators=(",", ":")).encode("utf-8"), self.endpoint)
            except OSError:
                pass

    def publish_telemetry(self, row, t=0.0):
        self.downlink.send(t, ("telemetry", telemetry_to_ue(row)))
        for kind, payload in self.downlink.receive(t):
            self._emit(kind, payload, t)

    def publish_overlay_summary(self, overlay, t=0.0):
        self.downlink.send(t, ("overlays", dict(overlay)))

    def poll_commands(self, t=0.0) -> List[Dict[str, Any]]:
        if self.sock is not None:
            while True:
                try:
                    data, _ = self.sock.recvfrom(65535)
                except (BlockingIOError, OSError):
                    break
                try:
                    cmd = json.loads(data.decode("utf-8"))
                except ValueError:
                    continue
                if cmd.get("type") == "cmd_vel" and cmd.get("_frame") == "UE_LH_cm_deg":
                    # UE forward cm/s, yaw-rate deg/s clockwise -> ENU m/s, rad/s CCW
                    cmd = {"type": "cmd_vel", "v": cmd.get("v", 0.0) / CM, "w": -math.radians(cmd.get("w", 0.0))}
                self.uplink.send(t, cmd)
        return list(self.uplink.receive(t))

    def close(self):
        if self.sock is not None:
            self.sock.close()
            self.sock = None
