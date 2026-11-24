#!/usr/bin/env python3
"""
VISOR — Visual Intelligence and Spatial Overlays for Robotic-control
====================================================================
Self-contained MuJoCo MVP testbed for planetary multi-rover supervisory
control with spatial affordance overlays (SpaceOps 2027).

Run:
    python visor.py

Optional MoonBot MJCF assets (open-source):
    git clone https://github.com/maneetchatterjee/MoonBot.git assets/moonbot

Controls:
    1 / 2 / 3   Select rover
    Tab         Cycle selected rover
    W A S D     Manual teleoperation (enter MANUAL mode)
    Space       Brake + return selected rover to AUTO WANDER
    RMB drag    Orbit camera
    Scroll      Zoom
    MMB drag    Pan
"""

from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import mujoco
    import mujoco.viewer
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "MuJoCo is required. Install with: pip install mujoco numpy"
    ) from exc


# =============================================================================
# SpaceOps 2027 — Architectural milestones & integration hooks (technical only)
# =============================================================================
#
# Milestone 1 (Current MVP)
# -------------------------
# MuJoCo multi-rover lunar terrain testbed with procedural heightfield regolith,
# rock/boulder obstacles, simplified six-wheel rocker-bogie–inspired chassis +
# articulated arm placeholders, mj_ray rangefinder fans, kinematic forward
# rollout green-gradient trajectory ribbons / corridors, dynamic keep-out
# envelopes, HUD overlay, and WASD supervisory override over autonomous wander.
#
# TODO(M1): Expand rocker-bogie passive differential linkages beyond the current
#           simplified skid-steer wheel actuation model.
# TODO(M1): Add mesh-based boulder assets when packaging allows (geom type=mesh).
# TODO(M1): Persist operator session metrics (override frequency, near-misses).
#
# Milestone 2 — ROS 2 & Latency Injection Bridge
# ----------------------------------------------
# Wrap the simulation state / command loop in ROS 2 nodes with configurable
# Earth–Moon light-time latency (1.5 s – 3.0 s) and intermittent communication-
# drop buffers. Synchronize command / telemetry schemas with Space Teams PRO
# (STP) so delayed teleop and buffered autonomy share a common wire format.
#
# TODO(M2): Introduce a LatencyBuffer[T] that queues CmdTwist / JointTarget
#           messages and releases them after a configurable one-way delay.
# TODO(M2): Publish /visor/telemetry and /visor/overlays as ROS 2 topics;
#           subscribe /visor/cmd_vel per rover with STP schema alignment.
# TODO(M2): Inject stochastic dropouts and reorder events; surface COMMS status
#           on the HUD (EARTH↔MOON latency + buffer depth).
# TODO(M2): Gate MANUAL WASD through the latency bridge so operators experience
#           delayed execution while AUTO continues locally on the far side.
#
# Milestone 3 — At-GRU Time-Series Telemetry Forecasting
# ------------------------------------------------------
# Replace the simple kinematic / bicycle-model rollout with a channel-independent
# Attention-Gated Recurrent Unit (At-GRU) that predicts multi-step joint
# kinematics, wheel motor current draws, and thermal accumulation minutes ahead.
#
# TODO(M3): Define a TelemetryWindow buffer (per-rover ring of proprioceptive /
#           actuator / thermal channels) feeding the At-GRU encoder.
# TODO(M3): Swap predict_trajectory_kinematic() for predict_trajectory_atgru()
#           producing mean paths + per-step variance for corridor width.
# TODO(M3): Export / import *.pt / *.onnx checkpoints; keep a pure-numpy fallback
#           path so the MVP still runs without ML runtime dependencies.
#
# Milestone 4 — Physics-Informed Neural Network (PINN) Regularization
# -------------------------------------------------------------------
# Couple At-GRU forecasts with PINN loss constraints grounded in rigid-body
# rocker-bogie kinematics, wheel–regolith slip / contact mechanics, and
# electro-thermal actuator limits. Use residual magnitudes to bound predictions
# and scale uncertainty-driven keep-out zones.
#
# TODO(M4): Add residual terms for non-holonomic chassis constraints, friction
#           cone / slip ratio limits, and I²R thermal accumulation.
# TODO(M4): Map PINN residual energy → keep-out radius inflation and ribbon
#           translucency so operators see forecast trustworthiness spatially.
# TODO(M4): Dual-horizon rendering: short-horizon high-trust ribbon + longer
#           horizon uncertainty cone derived from PINN-bounded variance.
#
# Milestone 5 — Full Spatial Affordance Suite & Hardware-in-the-Loop Validation
# -----------------------------------------------------------------------------
# Extend overlays to manipulator stress-gradient heatmaps, directional audio
# alerts for impending torque / collision breaches, comparative benchmarking
# (2D tabular console vs. VISOR spatial view), and preliminary physical
# rover / arm trials in the lab (HITL).
#
# TODO(M5): Colorize arm geoms by predicted joint torque / bending stress.
# TODO(M5): Spatialized audio cues keyed to keep-out encroachment bearing.
# TODO(M5): A/B benchmark harness logging reaction time and incident counts
#           for tabular telemetry vs. VISOR overlays under injected latency.
# TODO(M5): HITL bridge: mirror lab rover joint states into the MuJoCo twin and
#           project the same affordance overlays onto the physical workspace.
#
# =============================================================================


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
MOONBOT_DIR = ROOT / "assets" / "moonbot"

LUNAR_GRAVITY = (0.0, 0.0, -1.62)
N_ROVERS_DEFAULT = 3
TERRAIN_HALF_X = 18.0
TERRAIN_HALF_Y = 18.0
HFIELD_NROW = 96
HFIELD_NCOL = 96
HFIELD_PEAK = 1.1  # vertical scale (meters) for elevation ∈ [0, 1]

TRAJ_HORIZON_S = 4.0
TRAJ_DT = 0.12
RAY_COUNT = 9
RAY_FAN_DEG = 70.0
RAY_MAX_DIST = 6.0

WHEEL_SPEED = 6.0
TURN_RATE = 3.5
AUTO_CRUISE = 4.0
WAYPOINT_REACH = 1.25
HAZARD_STOP = 0.85
HAZARD_SLOW = 2.0

# GLFW key codes (viewer key_callback)
KEY_TAB = 258
KEY_SPACE = 32
KEY_W, KEY_A, KEY_S, KEY_D = 87, 65, 83, 68
KEY_1, KEY_2, KEY_3 = 49, 50, 51


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RoverCommand:
    """Skid-steer style velocity command (left / right track factors)."""

    left: float = 0.0
    right: float = 0.0
    mode: str = "AUTO"  # AUTO | MANUAL


@dataclass
class RoverState:
    index: int
    body_name: str
    waypoint: np.ndarray
    cmd: RoverCommand = field(default_factory=RoverCommand)
    speed: float = 0.0
    min_range: float = RAY_MAX_DIST
    yaw: float = 0.0
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))


# ---------------------------------------------------------------------------
# Terrain / scene builders
# ---------------------------------------------------------------------------

def generate_heightfield(nrow: int, ncol: int, rng: np.random.Generator) -> np.ndarray:
    """Procedural uneven lunar regolith with undulations and craters (0..1)."""
    y = np.linspace(-1.0, 1.0, nrow)
    x = np.linspace(-1.0, 1.0, ncol)
    xx, yy = np.meshgrid(x, y)

    h = 0.18 * np.sin(2.6 * xx) * np.cos(2.1 * yy)
    h += 0.10 * np.sin(6.5 * xx + 0.7) * np.sin(5.2 * yy - 0.4)
    h += 0.06 * np.sin(11.0 * xx) * np.cos(9.0 * yy)

    for _ in range(14):
        cx, cy = rng.uniform(-0.88, 0.88, size=2)
        radius = rng.uniform(0.07, 0.24)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        bowl = -np.exp(-((dist / radius) ** 2))
        rim = 0.35 * np.exp(-(((dist - radius * 0.85) / (radius * 0.25)) ** 2))
        h += 0.22 * (bowl + rim)

    h += 0.025 * rng.standard_normal((nrow, ncol))
    h = (h - h.min()) / (np.ptp(h) + 1e-8)
    return h.astype(np.float32)


def _rock_geoms_xml(rng: np.random.Generator, n_rocks: int = 14) -> str:
    """Scatter high-friction rock / boulder obstacle geoms across the zone."""
    chunks: List[str] = []
    for i in range(n_rocks):
        x = float(rng.uniform(-TERRAIN_HALF_X + 2.5, TERRAIN_HALF_X - 2.5))
        y = float(rng.uniform(-TERRAIN_HALF_Y + 2.5, TERRAIN_HALF_Y - 2.5))
        # Keep center clear for spawn
        if abs(x) < 3.5 and abs(y) < 3.5:
            x += 5.0 * np.sign(x) if abs(x) > 0.2 else 5.0
        z = float(rng.uniform(0.25, 0.55))
        kind = int(rng.integers(0, 3))
        yaw = float(rng.uniform(0, math.pi))
        friction = "1.8 0.05 0.01"
        rgba = f"{0.45 + 0.1 * (i % 3):.2f} {0.42:.2f} {0.38:.2f} 1"

        if kind == 0:
            # Ellipsoid boulder
            a, b, c = rng.uniform(0.35, 0.9, size=3)
            chunks.append(
                f"""
      <body name="rock_{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {yaw:.3f}">
        <geom name="rock_{i}_g" type="ellipsoid" size="{a:.3f} {b:.3f} {c:.3f}"
              rgba="{rgba}" friction="{friction}" condim="3" mass="40"/>
      </body>"""
            )
        elif kind == 1:
            # Box rock
            sx, sy, sz = rng.uniform(0.3, 0.85, size=3)
            chunks.append(
                f"""
      <body name="rock_{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {yaw:.3f}">
        <geom name="rock_{i}_g" type="box" size="{sx:.3f} {sy:.3f} {sz:.3f}"
              rgba="{rgba}" friction="{friction}" condim="3" mass="35"/>
      </body>"""
            )
        else:
            # Tall angular boulder (box + ellipsoid compound)
            sx, sy, sz = 0.4, 0.35, 0.55
            chunks.append(
                f"""
      <body name="rock_{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {yaw:.3f}">
        <geom name="rock_{i}_g" type="box" size="{sx:.3f} {sy:.3f} {sz:.3f}"
              rgba="{rgba}" friction="{friction}" condim="3" mass="30"/>
        <geom name="rock_{i}_g2" type="ellipsoid" size="0.35 0.3 0.4"
              pos="0.15 0 0.35" rgba="{rgba}" friction="{friction}" condim="3" mass="12"/>
      </body>"""
            )
    return "\n".join(chunks)


def discover_moonbot_xmls(directory: Path) -> List[Path]:
    """Return candidate MJCF/XML paths under assets/moonbot if present."""
    if not directory.is_dir():
        return []
    found: List[Path] = []
    for pattern in ("*.xml", "*.mjcf"):
        found.extend(sorted(directory.rglob(pattern)))
    # Prefer files that look like robot models
    scored = []
    for p in found:
        name = p.name.lower()
        score = 0
        if "moon" in name or "bot" in name or "rover" in name:
            score += 2
        if "scene" in name or "world" in name:
            score += 1
        scored.append((score, p))
    scored.sort(key=lambda t: (-t[0], str(t[1])))
    return [p for _, p in scored]


def build_scene_xml(n_rovers: int, rng: np.random.Generator) -> str:
    """Assemble a complete in-memory MJCF lunar multi-rover scene."""
    colors = [
        (0.20, 0.55, 0.85),
        (0.85, 0.35, 0.25),
        (0.30, 0.75, 0.45),
    ]
    spawns = [
        (-2.0, -1.5, 0.4),
        (2.0, 1.5, -0.5),
        (0.0, 3.0, 1.2),
    ]
    rover_bodies = []
    rover_acts = []
    for i in range(n_rovers):
        x, y, yaw = spawns[i % len(spawns)]
        rover_bodies.append(
            _rover_body_only(i, x, y, yaw, colors[i % len(colors)])
        )
        rover_acts.append(_rover_actuators_only(i))

    rocks = _rock_geoms_xml(rng)

    xml = f"""
<mujoco model="visor_lunar_mvp">
  <compiler angle="radian" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.002" gravity="{LUNAR_GRAVITY[0]} {LUNAR_GRAVITY[1]} {LUNAR_GRAVITY[2]}"
          cone="elliptic" impratio="5" viscosity="0" density="0" integrator="implicitfast"/>

  <visual>
    <headlight diffuse="0.7 0.7 0.7" ambient="0.25 0.25 0.28" specular="0.15 0.15 0.15"/>
    <rgba haze="0.15 0.15 0.18 1"/>
    <global azimuth="120" elevation="-55"/>
  </visual>

  <default>
    <geom contype="1" conaffinity="1" friction="1.2 0.05 0.01" solref="0.02 1" solimp="0.9 0.95 0.001"/>
    <joint damping="0.05" armature="0.01"/>
  </default>

  <asset>
    <hfield name="lunar_hfield" nrow="{HFIELD_NROW}" ncol="{HFIELD_NCOL}"
            size="{TERRAIN_HALF_X} {TERRAIN_HALF_Y} {HFIELD_PEAK} 0.12"/>
    <texture type="skybox" builtin="gradient" rgb1="0.02 0.02 0.05" rgb2="0.08 0.08 0.12" width="512" height="512"/>
    <texture name="regolith" type="2d" builtin="checker" rgb1="0.42 0.40 0.36" rgb2="0.35 0.33 0.30"
             width="512" height="512" mark="edge" markrgb="0.30 0.28 0.25"/>
    <material name="regolith_mat" texture="regolith" texrepeat="12 12" reflectance="0.05"/>
    <material name="rock_mat" rgba="0.48 0.44 0.40 1" reflectance="0.08"/>
  </asset>

  <worldbody>
    <light name="sun" pos="0 0 30" dir="0.2 0.2 -1" diffuse="0.95 0.92 0.85" specular="0.3 0.3 0.3"
           castshadow="true"/>
    <geom name="terrain" type="hfield" hfield="lunar_hfield" material="regolith_mat"
          friction="1.5 0.05 0.01" condim="3"/>
    {rocks}
    {"".join(rover_bodies)}
  </worldbody>

  <actuator>
    {"".join(rover_acts)}
  </actuator>
</mujoco>
"""
    return xml


def _rover_body_only(
    index: int, x: float, y: float, yaw: float, rgba: Tuple[float, float, float]
) -> str:
    r, g, b = rgba
    prefix = f"r{index}"
    wheel_xs = (-0.55, 0.0, 0.55)
    track = 0.48
    wheel_r, wheel_w = 0.16, 0.07
    z0 = 1.35
    wheels = []
    for y_off, side_name in ((-track, "L"), (track, "R")):
        for wi, wx in enumerate(wheel_xs):
            wname = f"{prefix}_w{side_name}{wi}"
            wheels.append(
                f"""
        <body name="{wname}" pos="{wx} {y_off} -0.22">
          <joint name="{wname}_j" type="hinge" axis="0 1 0" damping="0.02"/>
          <geom name="{wname}_g" type="cylinder" size="{wheel_r} {wheel_w}"
                rgba="0.12 0.12 0.14 1" friction="2.2 0.2 0.02" condim="6" mass="2.5"/>
        </body>"""
            )
    return f"""
    <body name="{prefix}_chassis" pos="{x:.3f} {y:.3f} {z0:.3f}" euler="0 0 {yaw:.3f}">
      <freejoint name="{prefix}_free"/>
      <geom name="{prefix}_body" type="box" size="0.70 0.40 0.14"
            rgba="{r} {g} {b} 1" friction="0.8 0.05 0.01" mass="28"/>
      <geom name="{prefix}_deck" type="box" size="0.55 0.32 0.04" pos="0 0 0.16"
            rgba="{r*0.85:.2f} {g*0.85:.2f} {b*0.85:.2f} 1" mass="4"/>
      <geom name="{prefix}_rocker_L" type="capsule" fromto="-0.55 -0.42 -0.05  0.55 -0.42 -0.05"
            size="0.04" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0" mass="1"/>
      <geom name="{prefix}_rocker_R" type="capsule" fromto="-0.55  0.42 -0.05  0.55  0.42 -0.05"
            size="0.04" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0" mass="1"/>
      <site name="{prefix}_lidar" pos="0.72 0 0.08" size="0.03" rgba="0.2 1 0.4 0.8"/>
      <body name="{prefix}_arm_base" pos="-0.15 0 0.22">
        <joint name="{prefix}_arm_yaw" type="hinge" axis="0 0 1" range="-2.5 2.5" damping="0.5"/>
        <geom type="cylinder" size="0.08 0.05" rgba="0.7 0.7 0.75 1" mass="1.5"/>
        <body name="{prefix}_arm_link1" pos="0 0 0.08">
          <joint name="{prefix}_arm_shoulder" type="hinge" axis="0 1 0" range="-1.4 1.4" damping="0.8"/>
          <geom type="capsule" fromto="0 0 0  0.45 0 0" size="0.045" rgba="0.85 0.55 0.2 1" mass="2"/>
          <body name="{prefix}_arm_link2" pos="0.45 0 0">
            <joint name="{prefix}_arm_elbow" type="hinge" axis="0 1 0" range="-2.0 2.0" damping="0.6"/>
            <geom type="capsule" fromto="0 0 0  0.35 0 0" size="0.035" rgba="0.9 0.6 0.25 1" mass="1.2"/>
            <geom type="box" size="0.04 0.06 0.03" pos="0.38 0 0" rgba="0.3 0.3 0.35 1" mass="0.4"/>
          </body>
        </body>
      </body>
      {"".join(wheels)}
    </body>
    """


def _rover_actuators_only(index: int) -> str:
    prefix = f"r{index}"
    acts = []
    for side_name in ("L", "R"):
        for wi in range(3):
            wname = f"{prefix}_w{side_name}{wi}"
            acts.append(
                f'<velocity name="{wname}_act" joint="{wname}_j" kv="20" gear="1" ctrlrange="-25 25"/>'
            )
    return "\n    ".join(acts)


# ---------------------------------------------------------------------------
# Sensing, prediction, control
# ---------------------------------------------------------------------------

def body_pose(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> Tuple[np.ndarray, np.ndarray]:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    pos = data.xpos[bid].copy()
    mat = data.xmat[bid].reshape(3, 3).copy()
    return pos, mat


def yaw_from_mat(mat: np.ndarray) -> float:
    return float(math.atan2(mat[1, 0], mat[0, 0]))


def cast_rangefinder_fan(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    origin: np.ndarray,
    yaw: float,
    body_exclude: int,
) -> List[Tuple[np.ndarray, np.ndarray, float, bool]]:
    """
    Forward fan of mj_ray casts.
    Returns list of (origin, end_or_hit, distance, hit_flag).
    """
    results = []
    geomid = np.array([-1], dtype=np.int32)
    half = math.radians(RAY_FAN_DEG) / 2.0
    for i in range(RAY_COUNT):
        t = i / max(RAY_COUNT - 1, 1)
        ang = yaw - half + t * 2.0 * half
        direction = np.array([math.cos(ang), math.sin(ang), -0.04], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        # geomgroup: all groups enabled
        geomgroup = np.ones(6, dtype=np.uint8)
        dist = mujoco.mj_ray(
            model,
            data,
            origin,
            direction,
            geomgroup,
            1,  # flg_static include static
            body_exclude,
            geomid,
        )
        hit = dist >= 0.0 and dist < RAY_MAX_DIST
        travel = float(dist) if hit else RAY_MAX_DIST
        end = origin + direction * travel
        results.append((origin.copy(), end, travel, hit))
    return results


def predict_trajectory_kinematic(
    pos: np.ndarray,
    yaw: float,
    v: float,
    omega: float,
    corridor_half_width: float,
    horizon_s: float = TRAJ_HORIZON_S,
    dt: float = TRAJ_DT,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Milestone 1 kinematic / bicycle-style rollout on the ground plane.

    Milestone 3 hook: replace with At-GRU multi-step forecast.
    Milestone 4 hook: inflate corridor via PINN residual uncertainty.
    """
    n = int(horizon_s / dt)
    center = np.zeros((n, 3), dtype=np.float64)
    widths = np.zeros(n, dtype=np.float64)
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    th = yaw
    # Slight downhill bias from local slope is approximated as z hold;
    # full terrain-aware rollout is a Milestone 1 follow-on.
    for k in range(n):
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += omega * dt
        center[k] = (x, y, z)
        # Corridor widens gently with time (uncertainty stand-in)
        widths[k] = corridor_half_width * (1.0 + 0.08 * k * dt)
    return center, widths


def random_waypoint(rng: np.random.Generator, margin: float = 3.0) -> np.ndarray:
    return np.array(
        [
            rng.uniform(-TERRAIN_HALF_X + margin, TERRAIN_HALF_X - margin),
            rng.uniform(-TERRAIN_HALF_Y + margin, TERRAIN_HALF_Y - margin),
            0.0,
        ],
        dtype=np.float64,
    )


class FleetController:
    """Autonomous wander + hazard avoidance, with per-rover MANUAL override."""

    def __init__(self, n_rovers: int, rng: np.random.Generator):
        self.rng = rng
        self.rovers: List[RoverState] = [
            RoverState(index=i, body_name=f"r{i}_chassis", waypoint=random_waypoint(rng))
            for i in range(n_rovers)
        ]
        self.selected = 0
        # Simulated Earth–Moon latency buffer status (display only until M2)
        self.latency_s = 2.2
        self.latency_buffer_ok = True

    def select(self, index: int) -> None:
        if 0 <= index < len(self.rovers):
            self.selected = index

    def cycle(self) -> None:
        self.selected = (self.selected + 1) % len(self.rovers)

    def apply_manual_key(self, key: int) -> None:
        rover = self.rovers[self.selected]
        rover.cmd.mode = "MANUAL"
        if key == KEY_W:
            rover.cmd.left = WHEEL_SPEED
            rover.cmd.right = WHEEL_SPEED
        elif key == KEY_S:
            rover.cmd.left = -WHEEL_SPEED
            rover.cmd.right = -WHEEL_SPEED
        elif key == KEY_A:
            rover.cmd.left = -TURN_RATE
            rover.cmd.right = TURN_RATE
        elif key == KEY_D:
            rover.cmd.left = TURN_RATE
            rover.cmd.right = -TURN_RATE

    def brake_to_auto(self) -> None:
        rover = self.rovers[self.selected]
        rover.cmd.left = 0.0
        rover.cmd.right = 0.0
        rover.cmd.mode = "AUTO"
        rover.waypoint = random_waypoint(self.rng)

    def update(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ray_cache: dict,
    ) -> None:
        for rover in self.rovers:
            pos, mat = body_pose(model, data, rover.body_name)
            rover.pos = pos
            rover.yaw = yaw_from_mat(mat)
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rover.body_name)
            site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"r{rover.index}_lidar")
            origin = data.site_xpos[site_id].copy()
            rays = cast_rangefinder_fan(model, data, origin, rover.yaw, bid)
            ray_cache[rover.index] = rays
            rover.min_range = min((r[2] for r in rays), default=RAY_MAX_DIST)

            # Estimate planar speed from free-joint qvel if available
            jid = model.body_jntadr[bid]
            if jid >= 0 and model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                qvel_adr = model.jnt_dofadr[jid]
                vx, vy = data.qvel[qvel_adr], data.qvel[qvel_adr + 1]
                rover.speed = float(math.hypot(vx, vy))
            else:
                rover.speed = 0.5 * abs(rover.cmd.left + rover.cmd.right)

            if rover.cmd.mode == "MANUAL":
                continue

            # --- AUTO WANDER ---
            to_wp = rover.waypoint[:2] - pos[:2]
            dist_wp = float(np.linalg.norm(to_wp))
            if dist_wp < WAYPOINT_REACH:
                rover.waypoint = random_waypoint(self.rng)
                to_wp = rover.waypoint[:2] - pos[:2]
                dist_wp = float(np.linalg.norm(to_wp))

            desired_yaw = math.atan2(to_wp[1], to_wp[0])
            err = (desired_yaw - rover.yaw + math.pi) % (2 * math.pi) - math.pi

            # Peer avoidance: steer away from nearby rover centroids
            for other in self.rovers:
                if other.index == rover.index:
                    continue
                delta = pos[:2] - other.pos[:2]
                d = float(np.linalg.norm(delta))
                if d < 3.5 and d > 1e-3:
                    away = math.atan2(delta[1], delta[0])
                    blend = max(0.0, 1.0 - d / 3.5)
                    err = (1 - 0.55 * blend) * err + 0.55 * blend * (
                        (away - rover.yaw + math.pi) % (2 * math.pi) - math.pi
                    )

            cruise = AUTO_CRUISE
            if rover.min_range < HAZARD_STOP:
                cruise = 0.15
                # Turn toward the clearer side of the fan
                left_clear = np.mean([rays[i][2] for i in range(RAY_COUNT // 2)])
                right_clear = np.mean([rays[i][2] for i in range(RAY_COUNT // 2, RAY_COUNT)])
                err = 1.2 if left_clear > right_clear else -1.2
            elif rover.min_range < HAZARD_SLOW:
                cruise *= 0.35 + 0.65 * (rover.min_range / HAZARD_SLOW)
                # Bias away from nearest hit
                hit_angles = []
                half = math.radians(RAY_FAN_DEG) / 2.0
                for i, ray in enumerate(rays):
                    if ray[3]:
                        t = i / max(RAY_COUNT - 1, 1)
                        hit_angles.append(-half + t * 2.0 * half)
                if hit_angles:
                    err -= 0.8 * np.sign(np.mean(hit_angles))

            turn = float(np.clip(err, -1.0, 1.0))
            rover.cmd.left = cruise - 0.9 * turn
            rover.cmd.right = cruise + 0.9 * turn

    def write_controls(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        for rover in self.rovers:
            for side_name, value in (("L", rover.cmd.left), ("R", rover.cmd.right)):
                for wi in range(3):
                    aname = f"r{rover.index}_w{side_name}{wi}_act"
                    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                    if aid >= 0:
                        data.ctrl[aid] = value


# ---------------------------------------------------------------------------
# Visualization overlays (viewer.user_scn)
# ---------------------------------------------------------------------------

def _add_capsule(
    scn: mujoco.MjvScene,
    p1: np.ndarray,
    p2: np.ndarray,
    radius: float,
    rgba: Sequence[float],
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.zeros(9),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        radius,
        np.asarray(p1, dtype=np.float64),
        np.asarray(p2, dtype=np.float64),
    )


def _add_sphere(scn: mujoco.MjvScene, center: np.ndarray, radius: float, rgba: Sequence[float]) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    size = np.array([radius, 0, 0], dtype=np.float64)
    pos = np.asarray(center, dtype=np.float64)
    mat = np.eye(3, dtype=np.float64).flatten()
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        size,
        pos,
        mat,
        np.asarray(rgba, dtype=np.float32),
    )


def _lerp_rgba(a: Sequence[float], b: Sequence[float], t: float) -> List[float]:
    t = float(np.clip(t, 0.0, 1.0))
    return [a[i] + (b[i] - a[i]) * t for i in range(4)]


def draw_trajectory_ribbon(
    scn: mujoco.MjvScene,
    centerline: np.ndarray,
    widths: np.ndarray,
    selected: bool,
) -> None:
    """Tesla-FSD-style green → cyan translucent predictive corridor on the ground."""
    if len(centerline) < 2:
        return
    n = len(centerline)
    green = (0.15, 0.95, 0.35, 0.55 if selected else 0.28)
    cyan = (0.10, 0.85, 0.95, 0.15 if selected else 0.08)
    for i in range(n - 1):
        t = i / (n - 1)
        rgba = _lerp_rgba(green, cyan, t)
        p0 = centerline[i].copy()
        p1 = centerline[i + 1].copy()
        p0[2] = max(0.05, p0[2] - 0.25)
        p1[2] = max(0.05, p1[2] - 0.25)
        # Center spine
        _add_capsule(scn, p0, p1, 0.04 if selected else 0.025, rgba)
        # Corridor edge markers (wheel-track feel)
        fwd = p1[:2] - p0[:2]
        norm = math.hypot(fwd[0], fwd[1]) + 1e-9
        lateral = np.array([-fwd[1] / norm, fwd[0] / norm, 0.0]) * widths[i]
        left0, left1 = p0 + lateral, p1 + lateral
        right0, right1 = p0 - lateral, p1 - lateral
        edge = _lerp_rgba(green, cyan, t)
        edge[3] *= 0.7
        _add_capsule(scn, left0, left1, 0.02, edge)
        _add_capsule(scn, right0, right1, 0.02, edge)


def draw_rangefinder_rays(scn: mujoco.MjvScene, rays: List[Tuple[np.ndarray, np.ndarray, float, bool]]) -> None:
    for origin, end, dist, hit in rays:
        if hit:
            # Amber → red by proximity
            t = 1.0 - dist / RAY_MAX_DIST
            rgba = _lerp_rgba((1.0, 0.85, 0.15, 0.75), (1.0, 0.15, 0.1, 0.9), t)
            _add_capsule(scn, origin, end, 0.012, rgba)
            _add_sphere(scn, end, 0.06, (1.0, 0.2, 0.1, 0.95))
        else:
            _add_capsule(scn, origin, end, 0.008, (0.25, 0.95, 0.4, 0.35))


def draw_keepout_ring(
    scn: mujoco.MjvScene,
    center: np.ndarray,
    radius: float,
    rgba: Sequence[float],
    segments: int = 28,
) -> None:
    z = max(0.08, float(center[2]) - 0.2)
    pts = []
    for i in range(segments):
        ang = 2 * math.pi * i / segments
        pts.append(
            np.array(
                [center[0] + radius * math.cos(ang), center[1] + radius * math.sin(ang), z],
                dtype=np.float64,
            )
        )
    for i in range(segments):
        _add_capsule(scn, pts[i], pts[(i + 1) % segments], 0.025, rgba)


def render_overlays(
    viewer: mujoco.viewer.Handle,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    fleet: FleetController,
    ray_cache: dict,
    rock_body_ids: List[int],
) -> None:
    scn = viewer.user_scn
    scn.ngeom = 0

    for rover in fleet.rovers:
        selected = rover.index == fleet.selected
        v = 0.5 * (rover.cmd.left + rover.cmd.right)
        omega = (rover.cmd.right - rover.cmd.left) * 0.55
        half_w = 0.55 + 0.15 * abs(v)
        centerline, widths = predict_trajectory_kinematic(
            rover.pos, rover.yaw, v=v * 0.55, omega=omega * 0.45, corridor_half_width=half_w
        )
        draw_trajectory_ribbon(scn, centerline, widths, selected=selected)

        rays = ray_cache.get(rover.index, [])
        draw_rangefinder_rays(scn, rays)

        # Peer keep-out expands with speed / uncertainty stand-in
        ko = 1.1 + 0.35 * rover.speed + (0.15 if selected else 0.0)
        rgba = (1.0, 0.45, 0.15, 0.55) if selected else (1.0, 0.55, 0.2, 0.3)
        draw_keepout_ring(scn, rover.pos, ko, rgba)

    # Rock hazard keep-outs (static + slight speed-agnostic buffer)
    for bid in rock_body_ids:
        pos = data.xpos[bid]
        draw_keepout_ring(scn, pos, 1.15, (0.9, 0.25, 0.2, 0.35), segments=20)

    # HUD (MuJoCo 3.x add_overlay → 4.x set_texts)
    sel = fleet.rovers[fleet.selected]
    mode = "MANUAL WASD" if sel.cmd.mode == "MANUAL" else "AUTO WANDER"
    latency = (
        f"EARTH-MOON LATENCY  {fleet.latency_s:.1f}s  "
        f"BUFFER={'OK' if fleet.latency_buffer_ok else 'DROP'}"
    )
    # Milestone 2: replace static latency readout with live LatencyBuffer depth.
    font = mujoco.mjtFontScale.mjFONTSCALE_150
    top = mujoco.mjtGridPos.mjGRID_TOPLEFT
    bot = mujoco.mjtGridPos.mjGRID_BOTTOMLEFT
    viewer.set_texts(
        [
            (font, top, "VISOR MVP", f"Rover {sel.index + 1}/{len(fleet.rovers)}  |  {mode}"),
            (font, top, "Speed / Min range", f"{sel.speed:.2f} m/s    {sel.min_range:.2f} m"),
            (font, top, "Comms", latency),
            (font, bot, "Keys", "1-3/Tab select | WASD manual | Space auto"),
        ]
    )


# ---------------------------------------------------------------------------
# Model load / MoonBot optional path
# ---------------------------------------------------------------------------

def apply_heightfield(model: mujoco.MjModel, elevation: np.ndarray) -> None:
    nrow, ncol = elevation.shape
    assert nrow == model.hfield_nrow[0] and ncol == model.hfield_ncol[0]
    # MuJoCo stores hfield_data as (nrow, ncol) row-major
    adr = model.hfield_adr[0]
    model.hfield_data[adr : adr + nrow * ncol] = elevation.reshape(-1)


def load_model(n_rovers: int, rng: np.random.Generator) -> Tuple[mujoco.MjModel, str]:
    """
    Build the procedural scene. If MoonBot XMLs exist under assets/moonbot/,
    report them and keep the procedural fleet as the guaranteed runnable path.
    (Direct include of upstream MoonBot trees varies by repo layout; M1 uses a
    clean discovery hook so future milestones can merge those assets.)
    """
    moonbot_files = discover_moonbot_xmls(MOONBOT_DIR)
    note = "procedural multi-rover MJCF (in-memory)"
    if moonbot_files:
        preview = ", ".join(p.name for p in moonbot_files[:4])
        note = (
            f"procedural fleet active; MoonBot XML candidates detected "
            f"({len(moonbot_files)}): {preview}"
            " — optional merge hook ready (see discover_moonbot_xmls)"
        )
        # Soft attempt: if a single simple scene XML exists at top level, we still
        # prefer procedural world composition for lunar gravity / overlays.
        # Future: mj_loadXML merge of robot bodies into this worldbody.
    xml = build_scene_xml(n_rovers, rng)
    model = mujoco.MjModel.from_xml_string(xml)
    elevation = generate_heightfield(HFIELD_NROW, HFIELD_NCOL, rng)
    apply_heightfield(model, elevation)
    return model, note


def collect_rock_body_ids(model: mujoco.MjModel) -> List[int]:
    ids = []
    for i in range(model.nbody):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if name and name.startswith("rock_"):
            ids.append(i)
    return ids


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    rng = np.random.default_rng(42)
    n_rovers = N_ROVERS_DEFAULT

    print("=" * 64)
    print(" VISOR — Visual Intelligence and Spatial Overlays for Robotic-control")
    print(" SpaceOps 2027 MVP testbed (Milestone 1)")
    print("=" * 64)

    model, load_note = load_model(n_rovers, rng)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    print(f" Scene: {load_note}")
    print(f" Gravity: {model.opt.gravity}")
    print(f" Rovers: {n_rovers}  |  Terrain: {HFIELD_NROW}x{HFIELD_NCOL} hfield")
    print(" Controls: 1/2/3/Tab select | WASD manual | Space → AUTO")
    print("-" * 64)

    fleet = FleetController(n_rovers, rng)
    rock_ids = collect_rock_body_ids(model)
    ray_cache: dict = {}

    def key_callback(keycode: int) -> None:
        if keycode == KEY_TAB:
            fleet.cycle()
        elif keycode in (KEY_1, KEY_2, KEY_3):
            fleet.select(keycode - KEY_1)
        elif keycode in (KEY_W, KEY_A, KEY_S, KEY_D):
            fleet.apply_manual_key(keycode)
        elif keycode == KEY_SPACE:
            fleet.brake_to_auto()

    with mujoco.viewer.launch_passive(
        model, data, key_callback=key_callback, show_left_ui=False, show_right_ui=False
    ) as viewer:
        # High-angle exocentric overview of the operating zone
        viewer.cam.lookat[:] = np.array([0.0, 0.0, 0.3])
        viewer.cam.distance = 28.0
        viewer.cam.azimuth = 90.0
        viewer.cam.elevation = -65.0

        # Ensure procedural heightfield elevation is uploaded to the render pipeline
        try:
            viewer.update_hfield(0)
        except Exception:
            pass

        sim_steps_per_frame = 10
        last_overlay = 0.0

        while viewer.is_running():
            step_start = time.time()

            fleet.update(model, data, ray_cache)
            fleet.write_controls(model, data)

            for _ in range(sim_steps_per_frame):
                mujoco.mj_step(model, data)

            # Overlays each frame
            render_overlays(viewer, model, data, fleet, ray_cache, rock_ids)
            viewer.sync()

            # Real-time pacing
            elapsed = time.time() - step_start
            target = model.opt.timestep * sim_steps_per_frame
            if elapsed < target:
                time.sleep(target - elapsed)

            # Lightweight console heartbeat
            now = time.time()
            if now - last_overlay > 2.0:
                sel = fleet.rovers[fleet.selected]
                print(
                    f"[VISOR] rover={sel.index+1} mode={sel.cmd.mode:6s} "
                    f"speed={sel.speed:.2f} min_rng={sel.min_range:.2f} "
                    f"latency={fleet.latency_s:.1f}s"
                )
                last_overlay = now

    return 0


if __name__ == "__main__":
    sys.exit(main())
