"""
ROS 2 bridge placeholder aligned with the SpaceTeamsROS topic layout.

``rclpy`` is imported lazily inside ``Ros2Bridge.__init__``: if ROS 2 is not
sourced, construction raises ``BridgeUnavailable`` with a clear message and
``visor.py`` continues standalone (``--bridge none``).

Topics (QoS: reliable, depth 10; telemetry best-effort-compatible):

    /visor/telemetry      std_msgs/String  JSON object, 43 SCHEMA.md columns @ 10 Hz
    /visor/overlays       std_msgs/String  JSON overlay digest (docking gate, sway, bed fit)
    /visor/comms_status   std_msgs/String  JSON link health (RTT, jitter, drops, blackout)
    /visor/cmd_vel        geometry_msgs/Twist  -> {"type": "cmd_vel", v = linear.x, w = angular.z}
    /visor/crane_cmd      std_msgs/Float64MultiArray [slew rad/s, luff rad/s, hoist m/s, latch(0/1/-1)]

JSON-over-String keeps the placeholder dependency-free (no custom .msg build);
TODO(STP-ROS): replace with a ``visor_msgs/Telemetry`` message whose fields are
exactly ``SCHEMA_ROLLOUT_COLUMNS`` once the SpaceTeamsROS package is frozen.

Column -> ROS mapping (REP-103 ENU, meters / radians, matches SCHEMA.md Sec. 1):
    x, y, z, roll, pitch, yaw     -> nav_msgs/Odometry pose (future)
    vx, vy, wz                    -> Odometry twist (body frame)
    imu_*                         -> sensor_msgs/Imu (linear_acceleration / angular_velocity)
    hitch_angle, boom_*, sway_*   -> sensor_msgs/JointState (future)
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from .base import LatencyCommChannel, SimBridge, schema_row

TOPICS = {
    "telemetry": "/visor/telemetry",
    "cmd_vel": "/visor/cmd_vel",
    "crane_cmd": "/visor/crane_cmd",
    "overlays": "/visor/overlays",
    "comms_status": "/visor/comms_status",
}


class BridgeUnavailable(RuntimeError):
    pass


class Ros2Bridge(SimBridge):
    """rclpy node ``visor_bridge`` publishing SCHEMA telemetry, subscribing to commands."""

    name = "ros2"

    def __init__(self, node_name: str = "visor_bridge",
                 uplink: Optional[LatencyCommChannel] = None,
                 downlink: Optional[LatencyCommChannel] = None):
        super().__init__(uplink, downlink)
        try:
            import rclpy  # type: ignore
            from geometry_msgs.msg import Twist  # type: ignore
            from std_msgs.msg import Float64MultiArray, String  # type: ignore
        except Exception as exc:  # ImportError, missing ROS env, ...
            raise BridgeUnavailable(
                "rclpy / ROS 2 Python packages not found. Source your ROS 2 install "
                "(e.g. `source /opt/ros/humble/setup.bash`) or run with --bridge none."
            ) from exc
        self._rclpy = rclpy
        self._String = String
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node(node_name)
        self.pub_tel = self.node.create_publisher(String, TOPICS["telemetry"], 10)
        self.pub_ov = self.node.create_publisher(String, TOPICS["overlays"], 10)
        self.pub_comms = self.node.create_publisher(String, TOPICS["comms_status"], 10)
        self._inbox: List[Dict[str, Any]] = []
        self.node.create_subscription(Twist, TOPICS["cmd_vel"], self._on_twist, 10)
        self.node.create_subscription(Float64MultiArray, TOPICS["crane_cmd"], self._on_crane, 10)
        self._t = 0.0

    # --- ROS callbacks -> uplink channel (latency / drop emulation) ----------
    def _on_twist(self, msg) -> None:
        self.uplink.send(self._t, {"type": "cmd_vel", "v": float(msg.linear.x), "w": float(msg.angular.z)})

    def _on_crane(self, msg) -> None:
        d = list(msg.data) + [0.0] * 4
        cmd: Dict[str, Any] = {"type": "crane_cmd", "slew": d[0], "luff": d[1], "hoist": d[2]}
        if d[3] > 0.5:
            cmd["latch"] = True
        elif d[3] < -0.5:
            cmd["latch"] = False
        self.uplink.send(self._t, cmd)

    # --- SimBridge API --------------------------------------------------------
    def _publish(self, pub, payload: Dict[str, Any]) -> None:
        msg = self._String()
        msg.data = json.dumps(payload, separators=(",", ":"))
        pub.publish(msg)

    def publish_telemetry(self, row, t=0.0):
        self._t = t
        self.downlink.send(t, ("tel", schema_row(row)))
        for kind, payload in self.downlink.receive(t):
            self._publish(self.pub_tel if kind == "tel" else self.pub_ov, payload)
        self._publish(self.pub_comms, self.get_comms_status(t))

    def publish_overlay_summary(self, overlay, t=0.0):
        self.downlink.send(t, ("ov", dict(overlay)))

    def poll_commands(self, t=0.0):
        self._t = t
        self._rclpy.spin_once(self.node, timeout_sec=0.0)
        return list(self.uplink.receive(t))

    def close(self):
        try:
            self.node.destroy_node()
            if self._rclpy.ok():
                self._rclpy.shutdown()
        except Exception:
            pass
