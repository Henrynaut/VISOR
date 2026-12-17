#!/usr/bin/env python3
"""
VISOR - Visual Intelligence and Spatial Overlays for Robotic-control
====================================================================
Phase 1 MuJoCo prototyping testbed for planetary multi-robot supervisory
control with spatial affordance overlays (SpaceOps 2027).

Note: This script serves as the Dec 2026 Phase 1 sandbox for UI/UX prototyping,
synthetic rollout generation, and verifying the `forecasting/` Python API
before migrating to Space Teams PRO (Unreal/Chaos Physics + SpaceTeamsROS).

Run:
    python visor.py

Optional MoonBot MJCF assets (open-source):
    git clone https://github.com/maneetchatterjee/MoonBot.git assets/moonbot

Controls (also mirrored by on-screen HUD widgets):
    1 / 2 / 3     Select rover (or click [ Rover N ] buttons)
    Tab           Cycle selected rover
    W A S D       Manual teleoperation (hold keys)
    Space         Brake + return selected rover to AUTO WANDER
                  (or click [ Auto Wander ])
    [ / ]         Step Earth-Moon round-trip latency -/+ 0.25 s (or drag slider)
    C             Toggle smooth camera follow on selected rover
    R             Reset exocentric overview camera
    LMB / RMB     Orbit azimuth & elevation (outside UI widgets)
    MMB / Shift+LMB   Pan across the arena
    Scroll        Zoom

Picture-in-Picture: bottom-right "PILOT CAM" shows the selected rover's
forward mast view with the same trajectory / rangefinder overlays.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import mujoco
    from mujoco.glfw import glfw
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "MuJoCo is required. Install with: pip install mujoco numpy"
    ) from exc


# =============================================================================
# SpaceOps 2027 - Architectural Milestones & Integration Hooks
# =============================================================================
#
# Phase 1 (Dec 2026 MVP - Current MuJoCo Sandbox)
# -----------------------------------------------
# Self-contained MuJoCo lunar south-pole testbed with procedural heightfield
# regolith, rock/boulder obstacles, simplified six-wheel chassis + arm
# placeholders, mj_ray rangefinder fans, kinematic forward rollout corridors,
# dynamic keep-out envelopes, HUD overlay, and WASD supervisory override.
#
# TODO(P1-UI): Add a Baseline vs. VISOR toggle (hides 3D overlays/ghosts and
#              exposes raw 2D telemetry + delayed Pilot Cam) plus CSV trial
#              logging (completion_time_s, idle_wait_pct, boundary_breaches,
#              limit_breaches) per SCHEMA.md.
# TODO(P1-SCENARIOS): Add lightweight MuJoCo prototyping fixtures for:
#              - Scenario A: Hinged unpressurized carrier trailer (hitch_angle)
#              - Scenario B: Overhead boom + <spatial> tendon crane hoist
#                (sway_x, sway_y, hoist_tension) for synthetic data generation.
#
# Phase 1B / 2A - Standalone `forecasting/` Engine (At-GRU + PINN)
# ----------------------------------------------------------------
# Replace the planar kinematic rollout with the standalone `forecasting/`
# Python package (`VISORPredictor`), keeping all ML training/inference code
# decoupled from MuJoCo so it runs on TAMU HPRC A100 nodes and plugs directly
# into Space Teams PRO (ROS 2) in January.
#
# TODO(ML-ATGRU): Import `VISORPredictor` from `forecasting.predictor`.
#                 Maintain a per-agent 10 Hz rolling TelemetryWindow (50 steps /
#                 5.0 s lookback) matching SCHEMA.md (pose, vel, u_cmd,
#                 track_err_v, IMU, terrain slope, wheel slip, torque, and
#                 Maxon EC-i 52 electrical/thermal ODE states).
# TODO(ML-PINN):  Couple channel-independent At-GRU forecasts with AJ's PINN
#                 physics loss terms:
#                 - Scenario A: Nonholonomic articulated rover-trailer hitch
#                   kinematics (jackknife margin).
#                 - Scenario B: Spherical pendulum payload sway dynamics under
#                   lunar gravity (1.62 m/s^2) and boom-tip acceleration.
# TODO(ML-HORIZON): Support configurable 1.0 s to 8.0 s forecast horizons to
#                   match the full Earth-Moon RTT latency sweep (0s, 2.6s,
#                   4.0s, 6.0s-8.0s).
# TODO(ML-CUDA):  Keep inference behind `VISORPredictor.predict()` so Yotam can
#                 swap in `torch.compile` or custom A100 CUDA kernels without
#                 changing visualizer or ROS 2 integration code.
#
# Phase 2B (Jan 2027) - Space Teams PRO (STP) & SpaceTeamsROS Migration
# ---------------------------------------------------------------------
# Transition from this MuJoCo prototype to Space Teams PRO (Unreal Engine /
# Chaos Physics) for high-fidelity lunar south-pole DEMs, 1-5 deg low-sun
# lighting, and native `SpaceTeamsROS` telemetry streaming.
#
# TODO(STP-ROS):  Stand up a configurable ROS 2 Latency & Comm-Loss Node
#                 between the operator console and STP rovers/crane (0s IVA,
#                 2.6s/4.0s Earth nominal, 6.0s-8.0s degraded relay).
# TODO(STP-CRANE): Implement Scenario B crane in STP using an Unreal
#                  `UPhysicsConstraintComponent` (free angular swing + linear
#                  motor hoist) paired with a visual `UCableComponent`.
# TODO(STP-UI):   Port VISOR overlays into STP:
#                 - Scenario A: Swept-volume trailer corridor + hitch limit ring
#                 - Scenario B: Ghost payload, scaling sway cone, projected
#                   drop-zone reticle on carrier bed, and gated directional
#                   audio alerts (triggered only when limit_breach_prob > 0.85
#                   to avoid multimodal cognitive overload).
#
# =============================================================================


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
MOONBOT_DIR = ROOT / "assets" / "moonbot"

LUNAR_GRAVITY = (0.0, 0.0, -1.62)
N_ROVERS_DEFAULT = 3

# Previous arena was ~36 m x 36 m (half-size 18). 10x surface area => x sqrt(10)
# on each linear axis -> ~114 m x 114 m (half-size ~57 m). Rounded to a clean
# 50 m half-size (100 m x 100 m) for the south-pole operating zone.
TERRAIN_HALF_X = 50.0
TERRAIN_HALF_Y = 50.0
HFIELD_NROW = 256
HFIELD_NCOL = 256
HFIELD_PEAK = 2.4  # vertical scale (meters) for elevation in [0, 1]

# Construction / landing zone (regolith berms surround this pad)
PAD_CENTER = np.array([8.0, -6.0], dtype=np.float64)
PAD_HALF = 4.5

TRAJ_HORIZON_S = 5.0
TRAJ_DT = 0.10
RAY_COUNT = 11
RAY_FAN_DEG = 75.0
RAY_MAX_DIST = 8.0

WHEEL_SPEED = 6.5
TURN_RATE = 3.8
AUTO_CRUISE = 4.2
WAYPOINT_REACH = 1.8
HAZARD_STOP = 1.0
HAZARD_SLOW = 2.5

# Earth-Moon round-trip latency UI (seconds).
# Note: Phase 1 slider defaults to 2.6s RTT (0.0-5.0s); Phase 2 STP trials
# expand the latency sweep to 0.0s (IVA), 2.6s/4.0s (Earth), and 6.0-8.0s.
LATENCY_DEFAULT = 2.6
LATENCY_MIN = 0.0
LATENCY_MAX = 5.0
LATENCY_STEP = 0.25

WINDOW_W = 1600
WINDOW_H = 960

# GLFW key codes
KEY_TAB = glfw.KEY_TAB
KEY_SPACE = glfw.KEY_SPACE
KEY_W, KEY_A, KEY_S, KEY_D = glfw.KEY_W, glfw.KEY_A, glfw.KEY_S, glfw.KEY_D
KEY_1, KEY_2, KEY_3 = glfw.KEY_1, glfw.KEY_2, glfw.KEY_3
KEY_C, KEY_R = glfw.KEY_C, glfw.KEY_R
KEY_LBRACKET = glfw.KEY_LEFT_BRACKET
KEY_RBRACKET = glfw.KEY_RIGHT_BRACKET
KEY_ESCAPE = glfw.KEY_ESCAPE


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RoverCommand:
    """Skid-steer velocity command (left / right track factors in rad/s-ish)."""

    left: float = 0.0
    right: float = 0.0
    mode: str = "AUTO"  # AUTO | MANUAL


@dataclass
class RoverState:
    """Runtime pose / sensing snapshot for one rover in the fleet."""

    index: int
    body_name: str
    waypoint: np.ndarray
    cmd: RoverCommand = field(default_factory=RoverCommand)
    speed: float = 0.0
    min_range: float = RAY_MAX_DIST
    yaw: float = 0.0
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mat: np.ndarray = field(default_factory=lambda: np.eye(3))
    # TODO(ML-ATGRU): Attach a 50-step (5.0 s @ 10 Hz) ring buffer matching
    # SCHEMA.md columns (pose, vel, u_cmd, IMU, wheel_torque, motor_current,
    # motor_temp, and optional hitch_angle / sway_angle) for VISORPredictor.


@dataclass
class UIRect:
    """Axis-aligned HUD widget in framebuffer pixel coordinates (origin top-left)."""

    x: float
    y: float
    w: float
    h: float
    label: str
    kind: str  # rover | auto | slider_track | slider_knob
    value: int = -1  # rover index when kind == rover

    def contains(self, px: float, py: float) -> bool:
        return self.x <= px <= self.x + self.w and self.y <= py <= self.y + self.h


@dataclass
class CameraState:
    """Free-camera lookat / orbit parameters (exocentric overview)."""

    lookat: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 0.4]))
    distance: float = 55.0
    azimuth: float = 110.0
    elevation: float = -58.0
    follow: bool = False


# ---------------------------------------------------------------------------
# Terrain generation (hills, craters, berms)
# ---------------------------------------------------------------------------

def generate_heightfield(nrow: int, ncol: int, rng: np.random.Generator) -> np.ndarray:
    """
    Procedural lunar south-pole regolith elevation map normalized to [0, 1].

    Layers (in normalized map coords x,y in [-1, 1]):
      1. Rolling hills / ridges - multi-frequency sinusoids.
      2. Impact craters - Gaussian bowls with raised ejecta rims.
      3. Regolith berms - linear protective mounds around the landing pad.
      4. Fine-scale noise - micro-roughness for wheel contact variety.

    MuJoCo scales the [0, 1] elevation by ``hfield size[2]`` (HFIELD_PEAK).
    """
    y = np.linspace(-1.0, 1.0, nrow)
    x = np.linspace(-1.0, 1.0, ncol)
    xx, yy = np.meshgrid(x, y)

    # --- Rolling hills & ridges (lower spatial frequency on the 10x map) ---
    h = 0.22 * np.sin(1.8 * xx) * np.cos(1.4 * yy)
    h += 0.14 * np.sin(3.4 * xx + 0.6) * np.sin(2.8 * yy - 0.3)
    h += 0.08 * np.sin(6.2 * xx) * np.cos(5.5 * yy)
    h += 0.05 * np.sin(2.1 * (xx + yy)) * np.cos(1.7 * (xx - yy))

    # --- Impact craters with raised rims ---
    for _ in range(28):
        cx, cy = rng.uniform(-0.92, 0.92, size=2)
        radius = rng.uniform(0.04, 0.18)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        bowl = -np.exp(-((dist / radius) ** 2))
        rim = 0.40 * np.exp(-(((dist - radius * 0.88) / (radius * 0.22)) ** 2))
        h += (0.18 + 0.12 * rng.random()) * (bowl + rim)

    # --- Regolith berms around the construction / landing pad ---
    # Map PAD_CENTER from world meters into normalized heightfield coords.
    pad_nx = PAD_CENTER[0] / TERRAIN_HALF_X
    pad_ny = PAD_CENTER[1] / TERRAIN_HALF_Y
    pad_hx = PAD_HALF / TERRAIN_HALF_X
    pad_hy = PAD_HALF / TERRAIN_HALF_Y
    berm_half = 0.035  # normalized berm thickness

    def _berm_segment(x0, y0, x1, y1, width):
        """Raised mound along a line segment (distance-to-segment field)."""
        nonlocal h
        vx, vy = x1 - x0, y1 - y0
        seg_len2 = vx * vx + vy * vy + 1e-12
        t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / seg_len2, 0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        h += 0.28 * np.exp(-((d / width) ** 2))

    # Four berm walls around the pad (slightly open on +X for "approach")
    x_l, x_r = pad_nx - pad_hx, pad_nx + pad_hx
    y_b, y_t = pad_ny - pad_hy, pad_ny + pad_hy
    _berm_segment(x_l, y_b, x_r, y_b, berm_half)  # south
    _berm_segment(x_l, y_t, x_r, y_t, berm_half)  # north
    _berm_segment(x_l, y_b, x_l, y_t, berm_half)  # west
    _berm_segment(x_r, y_b, x_r, y_b + 0.55 * (y_t - y_b), berm_half)  # partial east

    # Curved outer berm ridge near the pad
    theta = np.linspace(-0.6, 1.8, 40)
    br = pad_hx + 0.08
    for i in range(len(theta) - 1):
        _berm_segment(
            pad_nx + br * np.cos(theta[i]),
            pad_ny + br * np.sin(theta[i]),
            pad_nx + br * np.cos(theta[i + 1]),
            pad_ny + br * np.sin(theta[i + 1]),
            berm_half * 0.7,
        )

    h += 0.02 * rng.standard_normal((nrow, ncol))
    h = (h - h.min()) / (np.ptp(h) + 1e-8)
    return h.astype(np.float32)


def _rock_geoms_xml(rng: np.random.Generator, n_rocks: int = 40) -> str:
    """Scatter high-friction rock / boulder obstacles across the expanded zone."""
    chunks: List[str] = []
    for i in range(n_rocks):
        x = float(rng.uniform(-TERRAIN_HALF_X + 4.0, TERRAIN_HALF_X - 4.0))
        y = float(rng.uniform(-TERRAIN_HALF_Y + 4.0, TERRAIN_HALF_Y - 4.0))
        # Keep spawn cluster and landing pad relatively clear
        if abs(x) < 5.0 and abs(y) < 5.0:
            x += 8.0 * (1.0 if x >= 0 else -1.0)
        if abs(x - PAD_CENTER[0]) < PAD_HALF + 2.0 and abs(y - PAD_CENTER[1]) < PAD_HALF + 2.0:
            x += 10.0
        z = float(rng.uniform(0.35, 0.75))
        kind = int(rng.integers(0, 3))
        yaw = float(rng.uniform(0, math.pi))
        friction = "1.9 0.08 0.02"
        rgba = f"{0.42 + 0.08 * (i % 4):.2f} {0.40:.2f} {0.36:.2f} 1"

        if kind == 0:
            a, b, c = rng.uniform(0.40, 1.1, size=3)
            chunks.append(
                f"""
      <body name="rock_{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {yaw:.3f}">
        <geom name="rock_{i}_g" type="ellipsoid" size="{a:.3f} {b:.3f} {c:.3f}"
              rgba="{rgba}" friction="{friction}" condim="3" mass="55"/>
      </body>"""
            )
        elif kind == 1:
            sx, sy, sz = rng.uniform(0.35, 1.0, size=3)
            chunks.append(
                f"""
      <body name="rock_{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {yaw:.3f}">
        <geom name="rock_{i}_g" type="box" size="{sx:.3f} {sy:.3f} {sz:.3f}"
              rgba="{rgba}" friction="{friction}" condim="3" mass="48"/>
      </body>"""
            )
        else:
            chunks.append(
                f"""
      <body name="rock_{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {yaw:.3f}">
        <geom name="rock_{i}_g" type="box" size="0.45 0.40 0.60"
              rgba="{rgba}" friction="{friction}" condim="3" mass="40"/>
        <geom name="rock_{i}_g2" type="ellipsoid" size="0.40 0.32 0.45"
              pos="0.18 0 0.40" rgba="{rgba}" friction="{friction}" condim="3" mass="18"/>
      </body>"""
            )
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# Rover MJCF - wheel axis convention (critical)
# ---------------------------------------------------------------------------
#
# Chassis frame: +X forward, +Y left, +Z up.
#
# Wheel hinge must spin about the lateral axle: axis="0 1 0".
#
# MuJoCo's default cylinder has its LONG AXIS along +Z (flat circular faces in
# the XY plane). For a rolling wheel we need the flat faces pointing along +-Y
# (disc in the XZ plane), so we rotate the geom by +90 deg about X:
#   euler="1.5707963 0 0"  <->  quat="0.7071068 0.7071068 0 0"
#
# Positive velocity-actuator ctrl then rolls the rover forward (+X) without
# end-over-end tumbling.
#

def _rover_body_only(
    index: int, x: float, y: float, yaw: float, rgba: Tuple[float, float, float]
) -> str:
    """Procedural MoonBot-inspired six-wheel chassis + 3-DOF arm + headlights."""
    r, g, b = rgba
    prefix = f"r{index}"
    wheel_xs = (-0.55, 0.0, 0.55)
    track = 0.48
    wheel_r, wheel_w = 0.16, 0.07
    z0 = 1.45

    wheels = []
    for y_off, side_name in ((-track, "L"), (track, "R")):
        for wi, wx in enumerate(wheel_xs):
            wname = f"{prefix}_w{side_name}{wi}"
            # Joint axis = axle (Y). Geom euler pitches cylinder so disc || XZ.
            wheels.append(
                f"""
        <body name="{wname}" pos="{wx:.3f} {y_off:.3f} -0.22">
          <joint name="{wname}_j" type="hinge" axis="0 1 0" damping="0.02"
                 armature="0.02"/>
          <geom name="{wname}_g" type="cylinder" size="{wheel_r} {wheel_w}"
                euler="1.5707963 0 0"
                rgba="0.12 0.12 0.14 1" friction="2.4 0.25 0.02" condim="6"
                mass="2.5"/>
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
      <!-- Forward rangefinder / pilot-cam mast site -->
      <site name="{prefix}_lidar" pos="0.72 0 0.10" size="0.03" rgba="0.2 1 0.4 0.8"/>
      <site name="{prefix}_cam" pos="0.70 0 0.22" size="0.025" rgba="0.9 0.9 1 0.6"
            zaxis="1 0 0"/>
      <!-- Forward headlights so Pilot Cam can see into south-pole crater shadow -->
      <light name="{prefix}_head_L" mode="fixed" pos="0.72 -0.16 0.14"
             dir="1 0 -0.08" diffuse="0.95 0.90 0.78" specular="0.2 0.2 0.18"
             cutoff="55" exponent="6" castshadow="false"/>
      <light name="{prefix}_head_R" mode="fixed" pos="0.72  0.16 0.14"
             dir="1 0 -0.08" diffuse="0.95 0.90 0.78" specular="0.2 0.2 0.18"
             cutoff="55" exponent="6" castshadow="false"/>
      <!-- Articulated manipulator arm placeholder (3 DOF) -->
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
                f'<velocity name="{wname}_act" joint="{wname}_j" kv="22" gear="1" '
                f'ctrlrange="-25 25"/>'
            )
    return "\n    ".join(acts)


def discover_moonbot_xmls(directory: Path) -> List[Path]:
    """Return candidate MJCF/XML paths under assets/moonbot if present."""
    if not directory.is_dir():
        return []
    found: List[Path] = []
    for pattern in ("*.xml", "*.mjcf"):
        found.extend(sorted(directory.rglob(pattern)))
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
    """
    Assemble the in-memory MJCF lunar south-pole multi-rover scene.

    Lighting notes (lunar south pole):
      - Pitch-black skybox (no atmospheric scattering).
      - Very low-elevation directional sun (~7 deg above horizon) for long shadows.
      - Low headlight ambient so crater floors stay dark without headlights.
    """
    colors = [
        (0.20, 0.55, 0.85),
        (0.85, 0.35, 0.25),
        (0.30, 0.75, 0.45),
    ]
    spawns = [
        (-3.0, -2.0, 0.5),
        (3.0, 2.0, -0.4),
        (0.0, 4.5, 1.1),
    ]
    rover_bodies = []
    rover_acts = []
    for i in range(n_rovers):
        x, y, yaw = spawns[i % len(spawns)]
        rover_bodies.append(_rover_body_only(i, x, y, yaw, colors[i % len(colors)]))
        rover_acts.append(_rover_actuators_only(i))

    rocks = _rock_geoms_xml(rng)

    # Sun direction: elevation ~7 deg, azimuth from NE. dir is the vector the light
    # points toward (from light position toward the scene).
    sun_elev_deg = 7.0
    sun_az_deg = 35.0
    el = math.radians(sun_elev_deg)
    az = math.radians(sun_az_deg)
    # Direction from sun toward ground (low angle -> mostly horizontal + slight down)
    sun_dir = (
        math.cos(el) * math.cos(az),
        math.cos(el) * math.sin(az),
        -math.sin(el),
    )
    # Place the light far along the opposite of dir
    sun_dist = 120.0
    sun_pos = (-sun_dir[0] * sun_dist, -sun_dir[1] * sun_dist, -sun_dir[2] * sun_dist)

    xml = f"""
<mujoco model="visor_lunar_south_pole">
  <compiler angle="radian" coordinate="local" inertiafromgeom="true"/>
  <option timestep="0.002" gravity="{LUNAR_GRAVITY[0]} {LUNAR_GRAVITY[1]} {LUNAR_GRAVITY[2]}"
          cone="elliptic" impratio="5" viscosity="0" density="0" integrator="implicitfast"/>

  <visual>
    <headlight diffuse="0.12 0.12 0.14" ambient="0.08 0.08 0.10" specular="0.05 0.05 0.05"/>
    <rgba haze="0 0 0 1"/>
    <global azimuth="110" elevation="-55"/>
    <map shadowclip="1.5" shadowscale="0.4"/>
    <quality shadowsize="4096"/>
  </visual>

  <default>
    <geom contype="1" conaffinity="1" friction="1.3 0.05 0.01" solref="0.02 1" solimp="0.9 0.95 0.001"/>
    <joint damping="0.05" armature="0.01"/>
  </default>

  <asset>
    <hfield name="lunar_hfield" nrow="{HFIELD_NROW}" ncol="{HFIELD_NCOL}"
            size="{TERRAIN_HALF_X} {TERRAIN_HALF_Y} {HFIELD_PEAK} 0.15"/>
    <texture type="skybox" builtin="gradient" rgb1="0 0 0" rgb2="0 0 0" width="512" height="512"/>
    <texture name="regolith" type="2d" builtin="checker" rgb1="0.38 0.36 0.32" rgb2="0.30 0.28 0.25"
             width="512" height="512" mark="edge" markrgb="0.25 0.23 0.20"/>
    <material name="regolith_mat" texture="regolith" texrepeat="28 28" reflectance="0.04"/>
  </asset>

  <worldbody>
    <light name="sun" directional="true" pos="{sun_pos[0]:.2f} {sun_pos[1]:.2f} {sun_pos[2]:.2f}"
           dir="{sun_dir[0]:.4f} {sun_dir[1]:.4f} {sun_dir[2]:.4f}"
           diffuse="1.0 0.95 0.82" specular="0.35 0.32 0.28" castshadow="true"/>
    <geom name="terrain" type="hfield" hfield="lunar_hfield" material="regolith_mat"
          friction="1.6 0.08 0.02" condim="3"/>
    <!-- Landing-pad marker (flat visual disc; berms are in the heightfield) -->
    <geom name="landing_pad" type="cylinder" size="{PAD_HALF} 0.04"
          pos="{PAD_CENTER[0]} {PAD_CENTER[1]} 0.9"
          rgba="0.55 0.52 0.45 0.55" contype="0" conaffinity="0"/>
    {rocks}
    {"".join(rover_bodies)}
  </worldbody>

  <actuator>
    {"".join(rover_acts)}
  </actuator>
</mujoco>
"""
    return xml


# ---------------------------------------------------------------------------
# Sensing, prediction, control
# ---------------------------------------------------------------------------

def body_pose(
    model: mujoco.MjModel, data: mujoco.MjData, body_name: str
) -> Tuple[np.ndarray, np.ndarray]:
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    return data.xpos[bid].copy(), data.xmat[bid].reshape(3, 3).copy()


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
    Forward fan of ``mj_ray`` casts from the mast site.

    Returns list of (origin, end_or_hit, distance, hit_flag).
    """
    results = []
    geomid = np.array([-1], dtype=np.int32)
    half = math.radians(RAY_FAN_DEG) / 2.0
    geomgroup = np.ones(6, dtype=np.uint8)
    for i in range(RAY_COUNT):
        t = i / max(RAY_COUNT - 1, 1)
        ang = yaw - half + t * 2.0 * half
        direction = np.array([math.cos(ang), math.sin(ang), -0.05], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        dist = mujoco.mj_ray(
            model, data, origin, direction, geomgroup, 1, body_exclude, geomid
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
    Phase 1 bicycle-style planar rollout (pure-NumPy fallback).

    Returns (centerline[N,3], half_widths[N]). Horizon should cover at least
    the Earth-Moon round-trip latency so the ghost avatar can sample along the
    ribbon.

    Integration hook (see SCHEMA.md):
        # from forecasting.predictor import VISORPredictor
        # out = predictor.predict(telemetry_window, horizon_s=horizon_s)
        # centerline = out["pred_pose"][:, :3]
        # widths = out["uncertainty_radius"]
        # if out["limit_breach_prob"] > 0.85: trigger_directional_audio()
    """
    n = max(2, int(horizon_s / dt))
    center = np.zeros((n, 3), dtype=np.float64)
    widths = np.zeros(n, dtype=np.float64)
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    th = yaw
    for k in range(n):
        x += v * math.cos(th) * dt
        y += v * math.sin(th) * dt
        th += omega * dt
        center[k] = (x, y, z)
        widths[k] = corridor_half_width * (1.0 + 0.06 * k * dt)
    return center, widths


def sample_pose_at_latency(
    centerline: np.ndarray,
    yaw0: float,
    v: float,
    omega: float,
    latency_s: float,
    dt: float = TRAJ_DT,
) -> Tuple[np.ndarray, float]:
    """
    Sample the predicted chassis pose at ``t + latency_s`` along the rollout.

    Used to place the translucent "ghost" rover avatar. When latency is 0 the
    ghost coincides with the live pose (drawn faintly).
    """
    if latency_s <= 1e-6 or len(centerline) == 0:
        return centerline[0].copy() if len(centerline) else np.zeros(3), yaw0
    idx = min(len(centerline) - 1, int(round(latency_s / dt)))
    pos = centerline[idx].copy()
    yaw = yaw0 + omega * (idx * dt)
    return pos, yaw


def random_waypoint(rng: np.random.Generator, margin: float = 6.0) -> np.ndarray:
    """Uniform wander target across the expanded south-pole arena."""
    return np.array(
        [
            rng.uniform(-TERRAIN_HALF_X + margin, TERRAIN_HALF_X - margin),
            rng.uniform(-TERRAIN_HALF_Y + margin, TERRAIN_HALF_Y - margin),
            0.0,
        ],
        dtype=np.float64,
    )


class FleetController:
    """
    Autonomous wander + hazard avoidance, with per-rover MANUAL WASD override.

    ``latency_s`` is the interactive Earth-Moon round-trip delay shown on the
    HUD slider. Phase 2 (SpaceTeamsROS) will inject this delay via a ROS 2
    latency buffer; the Phase 1 prototype uses it for ghost / keep-out previews.
    """

    def __init__(self, n_rovers: int, rng: np.random.Generator):
        self.rng = rng
        self.rovers: List[RoverState] = [
            RoverState(index=i, body_name=f"r{i}_chassis", waypoint=random_waypoint(rng))
            for i in range(n_rovers)
        ]
        self.selected = 0
        self.latency_s = LATENCY_DEFAULT
        self.latency_buffer_ok = True
        self.keys_down: Dict[int, bool] = {}

    def select(self, index: int) -> None:
        if 0 <= index < len(self.rovers):
            self.selected = index

    def cycle(self) -> None:
        self.selected = (self.selected + 1) % len(self.rovers)

    def set_latency(self, value: float) -> None:
        self.latency_s = float(np.clip(value, LATENCY_MIN, LATENCY_MAX))

    def nudge_latency(self, delta: float) -> None:
        self.set_latency(self.latency_s + delta)

    def brake_to_auto(self) -> None:
        rover = self.rovers[self.selected]
        rover.cmd.left = 0.0
        rover.cmd.right = 0.0
        rover.cmd.mode = "AUTO"
        rover.waypoint = random_waypoint(self.rng)

    def _apply_held_manual(self) -> None:
        """Continuous WASD while keys are held (GLFW press/release tracking)."""
        rover = self.rovers[self.selected]
        w = self.keys_down.get(KEY_W, False)
        a = self.keys_down.get(KEY_A, False)
        s = self.keys_down.get(KEY_S, False)
        d = self.keys_down.get(KEY_D, False)
        if not (w or a or s or d):
            return
        rover.cmd.mode = "MANUAL"
        left = right = 0.0
        if w:
            left += WHEEL_SPEED
            right += WHEEL_SPEED
        if s:
            left -= WHEEL_SPEED
            right -= WHEEL_SPEED
        if a:
            left -= TURN_RATE
            right += TURN_RATE
        if d:
            left += TURN_RATE
            right -= TURN_RATE
        rover.cmd.left = left
        rover.cmd.right = right

    def update(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ray_cache: dict,
    ) -> None:
        self._apply_held_manual()
        for rover in self.rovers:
            pos, mat = body_pose(model, data, rover.body_name)
            rover.pos = pos
            rover.mat = mat
            rover.yaw = yaw_from_mat(mat)
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rover.body_name)
            site_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_SITE, f"r{rover.index}_lidar"
            )
            origin = data.site_xpos[site_id].copy()
            rays = cast_rangefinder_fan(model, data, origin, rover.yaw, bid)
            ray_cache[rover.index] = rays
            rover.min_range = min((r[2] for r in rays), default=RAY_MAX_DIST)

            jid = model.body_jntadr[bid]
            if jid >= 0 and model.jnt_type[jid] == mujoco.mjtJoint.mjJNT_FREE:
                qvel_adr = model.jnt_dofadr[jid]
                vx, vy = data.qvel[qvel_adr], data.qvel[qvel_adr + 1]
                rover.speed = float(math.hypot(vx, vy))
            else:
                rover.speed = 0.5 * abs(rover.cmd.left + rover.cmd.right)

            if rover.cmd.mode == "MANUAL":
                continue

            # --- AUTO WANDER with rangefinder + peer avoidance ---
            to_wp = rover.waypoint[:2] - pos[:2]
            dist_wp = float(np.linalg.norm(to_wp))
            if dist_wp < WAYPOINT_REACH:
                rover.waypoint = random_waypoint(self.rng)
                to_wp = rover.waypoint[:2] - pos[:2]

            desired_yaw = math.atan2(to_wp[1], to_wp[0])
            err = (desired_yaw - rover.yaw + math.pi) % (2 * math.pi) - math.pi

            for other in self.rovers:
                if other.index == rover.index:
                    continue
                delta = pos[:2] - other.pos[:2]
                d = float(np.linalg.norm(delta))
                if 1e-3 < d < 4.5:
                    away = math.atan2(delta[1], delta[0])
                    blend = max(0.0, 1.0 - d / 4.5)
                    away_err = (away - rover.yaw + math.pi) % (2 * math.pi) - math.pi
                    err = (1 - 0.55 * blend) * err + 0.55 * blend * away_err

            cruise = AUTO_CRUISE
            if rover.min_range < HAZARD_STOP:
                cruise = 0.2
                left_clear = np.mean([rays[i][2] for i in range(RAY_COUNT // 2)])
                right_clear = np.mean(
                    [rays[i][2] for i in range(RAY_COUNT // 2, RAY_COUNT)]
                )
                err = 1.3 if left_clear > right_clear else -1.3
            elif rover.min_range < HAZARD_SLOW:
                cruise *= 0.35 + 0.65 * (rover.min_range / HAZARD_SLOW)
                half = math.radians(RAY_FAN_DEG) / 2.0
                hit_angles = []
                for i, ray in enumerate(rays):
                    if ray[3]:
                        t = i / max(RAY_COUNT - 1, 1)
                        hit_angles.append(-half + t * 2.0 * half)
                if hit_angles:
                    err -= 0.85 * np.sign(np.mean(hit_angles))

            turn = float(np.clip(err, -1.0, 1.0))
            rover.cmd.left = cruise - 0.95 * turn
            rover.cmd.right = cruise + 0.95 * turn

    def write_controls(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        for rover in self.rovers:
            for side_name, value in (("L", rover.cmd.left), ("R", rover.cmd.right)):
                for wi in range(3):
                    aname = f"r{rover.index}_w{side_name}{wi}_act"
                    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
                    if aid >= 0:
                        data.ctrl[aid] = value


# ---------------------------------------------------------------------------
# Visualization helpers (mjvGeom overlays)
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


def _add_sphere(
    scn: mujoco.MjvScene, center: np.ndarray, radius: float, rgba: Sequence[float]
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0, 0], dtype=np.float64),
        np.asarray(center, dtype=np.float64),
        np.eye(3, dtype=np.float64).flatten(),
        np.asarray(rgba, dtype=np.float32),
    )


def _add_box(
    scn: mujoco.MjvScene,
    center: np.ndarray,
    size: np.ndarray,
    mat3: np.ndarray,
    rgba: Sequence[float],
) -> None:
    if scn.ngeom >= scn.maxgeom:
        return
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_BOX,
        np.asarray(size, dtype=np.float64),
        np.asarray(center, dtype=np.float64),
        np.asarray(mat3, dtype=np.float64).reshape(9),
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
    """Green -> cyan translucent predictive corridor (Scenario A swept-volume base)."""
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
        p0[2] = max(0.08, p0[2] - 0.28)
        p1[2] = max(0.08, p1[2] - 0.28)
        _add_capsule(scn, p0, p1, 0.045 if selected else 0.028, rgba)
        fwd = p1[:2] - p0[:2]
        norm = math.hypot(fwd[0], fwd[1]) + 1e-9
        lateral = np.array([-fwd[1] / norm, fwd[0] / norm, 0.0]) * widths[i]
        edge = list(rgba)
        edge[3] *= 0.7
        _add_capsule(scn, p0 + lateral, p1 + lateral, 0.02, edge)
        _add_capsule(scn, p0 - lateral, p1 - lateral, 0.02, edge)


def draw_rangefinder_rays(
    scn: mujoco.MjvScene, rays: List[Tuple[np.ndarray, np.ndarray, float, bool]]
) -> None:
    for origin, end, dist, hit in rays:
        if hit:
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
    segments: int = 32,
) -> None:
    z = max(0.1, float(center[2]) - 0.25)
    pts = []
    for i in range(segments):
        ang = 2 * math.pi * i / segments
        pts.append(
            np.array(
                [
                    center[0] + radius * math.cos(ang),
                    center[1] + radius * math.sin(ang),
                    z,
                ],
                dtype=np.float64,
            )
        )
    for i in range(segments):
        _add_capsule(scn, pts[i], pts[(i + 1) % segments], 0.03, rgba)


def draw_selection_glow(scn: mujoco.MjvScene, pos: np.ndarray) -> None:
    """Bright selection ring under the active rover."""
    draw_keepout_ring(scn, pos, 1.35, (0.2, 1.0, 0.85, 0.85), segments=40)
    draw_keepout_ring(scn, pos, 1.55, (0.15, 0.7, 1.0, 0.35), segments=40)


def draw_ghost_rover(
    scn: mujoco.MjvScene,
    pos: np.ndarray,
    yaw: float,
    latency_s: float,
) -> None:
    """
    Semi-transparent green/cyan chassis silhouette at the latency-predicted pose.

    Keep-out around the ghost inflates with latency so operators see the growing
    spatial uncertainty envelope (placeholder for `uncertainty_radius` returned
    by `VISORPredictor.predict()`).
    """
    c, s = math.cos(yaw), math.sin(yaw)
    mat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgba_body = (0.15, 0.95, 0.75, 0.32)
    rgba_arm = (0.2, 0.85, 1.0, 0.28)
    _add_box(scn, pos, np.array([0.70, 0.40, 0.14]), mat, rgba_body)
    # Deck
    deck = pos + mat @ np.array([0.0, 0.0, 0.16])
    _add_box(scn, deck, np.array([0.55, 0.32, 0.04]), mat, rgba_body)
    # Simplified wheel discs (3 per side)
    for wx in (-0.55, 0.0, 0.55):
        for wy in (-0.48, 0.48):
            wp = pos + mat @ np.array([wx, wy, -0.22])
            _add_sphere(scn, wp, 0.14, (0.1, 0.8, 0.7, 0.25))
    # Arm stub
    arm = pos + mat @ np.array([-0.05, 0.0, 0.35])
    _add_capsule(
        scn, arm, arm + mat @ np.array([0.4, 0.0, 0.15]), 0.04, rgba_arm
    )
    # Latency-scaled uncertainty keep-out
    ko = 1.2 + 0.55 * latency_s + 0.08 * latency_s ** 2
    draw_keepout_ring(scn, pos, ko, (0.1, 1.0, 0.9, 0.45), segments=36)


def populate_overlay_geoms(
    scn: mujoco.MjvScene,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    fleet: FleetController,
    ray_cache: dict,
    rock_body_ids: List[int],
    traj_cache: dict,
) -> None:
    """Append all VISOR spatial affordance geoms onto an already-updated scene."""
    # NOTE: caller must mjv_updateScene first; we only append user geoms.
    # TODO(P1-UI): Skip overlay rendering when Baseline Mode is active for A/B trials.
    for rover in fleet.rovers:
        selected = rover.index == fleet.selected
        v = 0.5 * (rover.cmd.left + rover.cmd.right)
        omega = (rover.cmd.right - rover.cmd.left) * 0.55
        # Prefer command-informed rollout for teleop preview
        v_roll = np.clip(v * 0.35, -3.5, 3.5)
        if abs(v_roll) < 0.05 and rover.speed > 0.05:
            v_roll = rover.speed
        omega_roll = omega * 0.35
        half_w = 0.55 + 0.12 * abs(v_roll)
        horizon = max(TRAJ_HORIZON_S, fleet.latency_s + 1.0)
        centerline, widths = predict_trajectory_kinematic(
            rover.pos,
            rover.yaw,
            v=v_roll,
            omega=omega_roll,
            corridor_half_width=half_w,
            horizon_s=horizon,
        )
        traj_cache[rover.index] = (centerline, widths, v_roll, omega_roll)
        draw_trajectory_ribbon(scn, centerline, widths, selected=selected)
        draw_rangefinder_rays(scn, ray_cache.get(rover.index, []))

        ko = 1.15 + 0.35 * rover.speed + 0.25 * fleet.latency_s * (0.4 if selected else 0.15)
        rgba = (1.0, 0.45, 0.15, 0.55) if selected else (1.0, 0.55, 0.2, 0.28)
        draw_keepout_ring(scn, rover.pos, ko, rgba)

        if selected:
            draw_selection_glow(scn, rover.pos)
            gpos, gyaw = sample_pose_at_latency(
                centerline, rover.yaw, v_roll, omega_roll, fleet.latency_s
            )
            # Keep ghost near ground plane under predicted XY
            gpos[2] = rover.pos[2]
            draw_ghost_rover(scn, gpos, gyaw, fleet.latency_s)

    for bid in rock_body_ids:
        draw_keepout_ring(scn, data.xpos[bid], 1.2, (0.9, 0.25, 0.2, 0.32), segments=20)


# ---------------------------------------------------------------------------
# Model load
# ---------------------------------------------------------------------------

def apply_heightfield(model: mujoco.MjModel, elevation: np.ndarray) -> None:
    nrow, ncol = elevation.shape
    assert nrow == model.hfield_nrow[0] and ncol == model.hfield_ncol[0]
    adr = model.hfield_adr[0]
    model.hfield_data[adr : adr + nrow * ncol] = elevation.reshape(-1)


def load_model(n_rovers: int, rng: np.random.Generator) -> Tuple[mujoco.MjModel, str]:
    """Build procedural scene; discover optional MoonBot XMLs without requiring them."""
    moonbot_files = discover_moonbot_xmls(MOONBOT_DIR)
    note = "procedural multi-rover MJCF (in-memory)"
    if moonbot_files:
        preview = ", ".join(p.name for p in moonbot_files[:4])
        note = (
            f"procedural fleet active; MoonBot XML candidates detected "
            f"({len(moonbot_files)}): {preview}"
        )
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
# HUD layout & mouse hit-testing
# ---------------------------------------------------------------------------
#
# Layout is authored in *window* pixel coordinates (GLFW cursor space, origin
# top-left). Drawing converts to framebuffer pixels via HiDPI scale factors
# (fb_size / window_size) so Retina / 150%-DPI displays hit-test correctly.
#
# Vertical stack (top -> bottom), all ASCII for mjr_overlay bitmap fonts:
#   [dark panel]
#     telemetry key/value rows          (5 lines)
#     >=16px gap
#     [Rover1][Rover2][Rover3][Auto]    (buttons)
#     >=12px gap
#     [====slider====]  Latency: X.XXs  (track + readout to the right)
#

# Telemetry row count drives button Y so overlays never collide with widgets.
HUD_STATUS_LINES = 5
HUD_MARGIN = 12.0
HUD_PANEL_X = 10.0
HUD_PANEL_Y = 10.0
HUD_PANEL_W = 560.0
HUD_LINE_H = 22.0  # approx mjFONTSCALE_150 line height in window px
HUD_BTN_H = 30.0
HUD_BTN_W = 108.0
HUD_AUTO_W = 140.0
HUD_BTN_GAP = 8.0
HUD_SLIDER_H = 16.0
HUD_SLIDER_W = 220.0
HUD_GAP_AFTER_STATUS = 18.0
HUD_GAP_AFTER_BUTTONS = 14.0


def _hud_button_row_y() -> float:
    """Top-left Y of the rover button row (window coords)."""
    status_bottom = HUD_PANEL_Y + HUD_MARGIN + HUD_STATUS_LINES * HUD_LINE_H
    return status_bottom + HUD_GAP_AFTER_STATUS


def _hud_slider_row_y() -> float:
    return _hud_button_row_y() + HUD_BTN_H + HUD_GAP_AFTER_BUTTONS


def _hud_panel_height() -> float:
    """Tall enough for telemetry + buttons + slider + padding."""
    slider_bottom = _hud_slider_row_y() + max(HUD_SLIDER_H, 22.0)
    return (slider_bottom - HUD_PANEL_Y) + HUD_MARGIN + 8.0


def build_hud_layout(
    fleet: FleetController, follow: bool
) -> Tuple[List[UIRect], List[Tuple[str, str]], UIRect]:
    """
    Compute clickable widget rects (window / cursor space) and ASCII status rows.

    Returns (widgets, status_pairs, panel_rect).
    """
    widgets: List[UIRect] = []
    bx = HUD_PANEL_X + HUD_MARGIN
    by = _hud_button_row_y()

    for i in range(len(fleet.rovers)):
        widgets.append(
            UIRect(
                bx + i * (HUD_BTN_W + HUD_BTN_GAP),
                by,
                HUD_BTN_W,
                HUD_BTN_H,
                f"[ Rover {i + 1} ]",
                "rover",
                i,
            )
        )
    auto_x = bx + len(fleet.rovers) * (HUD_BTN_W + HUD_BTN_GAP) + 4.0
    widgets.append(UIRect(auto_x, by, HUD_AUTO_W, HUD_BTN_H, "[ Auto Wander ]", "auto"))

    sx = bx
    sy = _hud_slider_row_y()
    widgets.append(
        UIRect(sx, sy, HUD_SLIDER_W, HUD_SLIDER_H, "Earth-Moon Latency", "slider_track")
    )
    t = (fleet.latency_s - LATENCY_MIN) / (LATENCY_MAX - LATENCY_MIN + 1e-9)
    knob_w = 12.0
    knob_x = sx + t * (HUD_SLIDER_W - knob_w)
    widgets.append(
        UIRect(knob_x, sy - 5.0, knob_w, HUD_SLIDER_H + 10.0, "", "slider_knob")
    )

    sel = fleet.rovers[fleet.selected]
    mode = "MANUAL WASD" if sel.cmd.mode == "MANUAL" else "AUTO WANDER"
    arena = f"{int(2 * TERRAIN_HALF_X)}m x {int(2 * TERRAIN_HALF_Y)}m"
    status = [
        ("VISOR | Lunar South Pole", f"Arena {arena}"),
        ("Selected", f"Rover {sel.index + 1}  {mode}"),
        ("Speed / Min range", f"{sel.speed:.2f} m/s   {sel.min_range:.2f} m"),
        (
            "Earth-Moon latency",
            f"{fleet.latency_s:.2f}s  buffer={'OK' if fleet.latency_buffer_ok else 'DROP'}",
        ),
        ("Camera", "FOLLOW" if follow else "OVERVIEW (C follow, R reset)"),
    ]
    panel = UIRect(HUD_PANEL_X, HUD_PANEL_Y, HUD_PANEL_W, _hud_panel_height(), "", "panel")
    return widgets, status, panel


def hit_test_ui(widgets: List[UIRect], px: float, py: float) -> Optional[UIRect]:
    """Return the topmost widget containing the cursor (window coords), if any."""
    for w in reversed(widgets):
        if w.contains(px, py):
            return w
    return None


def _win_to_fb_rect(
    win_rect: UIRect, fb_h: int, scale_x: float, scale_y: float
) -> mujoco.MjrRect:
    """Convert a top-left window-space UIRect to a bottom-left framebuffer MjrRect."""
    x = int(round(win_rect.x * scale_x))
    h = max(1, int(round(win_rect.h * scale_y)))
    y_bl = int(round(fb_h - (win_rect.y + win_rect.h) * scale_y))
    w = max(1, int(round(win_rect.w * scale_x)))
    return mujoco.MjrRect(x, y_bl, w, h)


# ---------------------------------------------------------------------------
# Custom GLFW application (dual viewport + interactive HUD)
# ---------------------------------------------------------------------------

class VisorApp:
    """
    Interactive VISOR window.

    Rendering pipeline each frame:
      1. Step physics + fleet / sensing update.
      2. Update free camera (overview) and pilot camera (selected rover mast).
      3. ``mjv_updateScene`` for the overview -> append overlay geoms -> ``mjr_render``.
      4. Rebuild scene for the pilot camera -> same overlays -> PiP ``mjr_render``.
      5. Draw HUD rectangles / overlays and handle mouse hit-testing.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, fleet: FleetController):
        self.model = model
        self.data = data
        self.fleet = fleet
        self.rock_ids = collect_rock_body_ids(model)
        self.ray_cache: dict = {}
        self.traj_cache: dict = {}

        self.cam = CameraState()
        self._reset_overview_camera()

        self.mj_cam = mujoco.MjvCamera()
        self.pilot_cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.scn = mujoco.MjvScene(model, maxgeom=100000)
        # Separate scene buffer for PiP so overview user-geoms are not required
        # to survive a second mjv_updateScene call.
        self.scn_pip = mujoco.MjvScene(model, maxgeom=100000)

        self._apply_cam_to_mj()

        if not glfw.init():
            raise RuntimeError("Could not initialize GLFW")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.window = glfw.create_window(WINDOW_W, WINDOW_H, "VISOR - Lunar South Pole", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Could not create GLFW window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        self.ctx = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

        # Mouse / UI state
        self.button_left = False
        self.button_middle = False
        self.button_right = False
        self.last_x = 0.0
        self.last_y = 0.0
        self.shift_down = False
        self.dragging_slider = False
        self.widgets: List[UIRect] = []
        self._running = True

        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor)
        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_scroll_callback(self.window, self._on_scroll)

    # --- camera helpers -----------------------------------------------------

    def _reset_overview_camera(self) -> None:
        self.cam.lookat[:] = np.array([0.0, 0.0, 0.5])
        self.cam.distance = 55.0
        self.cam.azimuth = 110.0
        self.cam.elevation = -58.0
        self.cam.follow = False

    def _apply_cam_to_mj(self) -> None:
        self.mj_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.mj_cam.lookat[:] = self.cam.lookat
        self.mj_cam.distance = self.cam.distance
        self.mj_cam.azimuth = self.cam.azimuth
        # Soft clamp elevation away from +-90 deg to avoid gimbal lock near nadir
        self.mj_cam.elevation = float(np.clip(self.cam.elevation, -89.0, 89.0))

    def _update_follow(self) -> None:
        if not self.cam.follow:
            return
        sel = self.fleet.rovers[self.fleet.selected]
        target = sel.pos.copy()
        self.cam.lookat[:] = self.cam.lookat * 0.85 + target * 0.15

    def _update_pilot_camera(self) -> None:
        """
        First-person forward bumper/mast camera on the selected rover.

        MuJoCo free-camera convention places the eye at
            lookat + distance * (cos(el)*cos(az), cos(el)*sin(az), sin(el))
        i.e. azimuth/elevation describe the vector from lookat *to* the camera.
        We mount the eye slightly in front of and above the bumper so it is
        never clipped inside the chassis mesh or buried under the heightfield.
        """
        sel = self.fleet.rovers[self.fleet.selected]
        forward = sel.mat[:, 0].copy()
        chassis = sel.pos

        # Bumper is at ~+0.70 m in chassis +X; place the eye just past it and
        # above the deck so the near clip never sits inside the body mesh
        # (an eye at +0.55 would be buried in the 0.70-half-extent chassis box
        # and the PiP would render solid black / clipped).
        world_up = np.array([0.0, 0.0, 1.0])
        eye = chassis + forward * 0.90 + world_up * 0.45
        # Look forward and only slightly down so the horizon / sunlit ridges
        # remain in frame under low south-pole illumination.
        target = chassis + forward * 8.0 + world_up * 0.05

        # Vector from lookat target to eye (matches mjv free-camera placement)
        delta = eye - target
        dist = float(np.linalg.norm(delta))
        if dist < 1e-3:
            dist = 1.0
            delta = -forward * dist
        az = math.degrees(math.atan2(delta[1], delta[0]))
        horiz = math.hypot(delta[0], delta[1]) + 1e-9
        el = math.degrees(math.atan2(delta[2], horiz))

        self.pilot_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.pilot_cam.lookat[:] = target
        self.pilot_cam.distance = dist
        self.pilot_cam.azimuth = az
        self.pilot_cam.elevation = float(np.clip(el, -89.0, 89.0))

    # --- input --------------------------------------------------------------

    def _on_key(self, window, key, scancode, action, mods) -> None:
        if action == glfw.PRESS:
            self.fleet.keys_down[key] = True
            self.shift_down = bool(mods & glfw.MOD_SHIFT)
            if key == KEY_ESCAPE:
                self._running = False
            elif key == KEY_TAB:
                self.fleet.cycle()
            elif key in (KEY_1, KEY_2, KEY_3):
                self.fleet.select(key - KEY_1)
            elif key == KEY_SPACE:
                self.fleet.brake_to_auto()
            elif key == KEY_LBRACKET:
                self.fleet.nudge_latency(-LATENCY_STEP)
            elif key == KEY_RBRACKET:
                self.fleet.nudge_latency(LATENCY_STEP)
            elif key == KEY_C:
                self.cam.follow = not self.cam.follow
            elif key == KEY_R:
                self._reset_overview_camera()
        elif action == glfw.RELEASE:
            self.fleet.keys_down[key] = False
            if key in (glfw.KEY_LEFT_SHIFT, glfw.KEY_RIGHT_SHIFT):
                self.shift_down = bool(mods & glfw.MOD_SHIFT)

    def _cursor_window(self) -> Tuple[float, float]:
        """GLFW cursor position in window coordinates (origin top-left)."""
        return glfw.get_cursor_pos(self.window)

    def _on_mouse_button(self, window, button, action, mods) -> None:
        self.shift_down = bool(mods & glfw.MOD_SHIFT)
        x, y = self._cursor_window()
        if action == glfw.PRESS:
            hit = hit_test_ui(self.widgets, x, y)
            if hit is not None:
                if hit.kind == "rover":
                    self.fleet.select(hit.value)
                    return
                if hit.kind == "auto":
                    self.fleet.brake_to_auto()
                    return
                if hit.kind in ("slider_track", "slider_knob"):
                    self.dragging_slider = True
                    self._slider_set_from_x(x)
                    return
            # Outside UI -> camera manipulation
            if button == glfw.MOUSE_BUTTON_LEFT:
                self.button_left = True
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                self.button_right = True
            elif button == glfw.MOUSE_BUTTON_MIDDLE:
                self.button_middle = True
        else:
            self.dragging_slider = False
            if button == glfw.MOUSE_BUTTON_LEFT:
                self.button_left = False
            elif button == glfw.MOUSE_BUTTON_RIGHT:
                self.button_right = False
            elif button == glfw.MOUSE_BUTTON_MIDDLE:
                self.button_middle = False

    def _slider_set_from_x(self, px_window: float) -> None:
        """Map window-space cursor X onto the latency slider track."""
        track = next((w for w in self.widgets if w.kind == "slider_track"), None)
        if track is None:
            return
        t = (px_window - track.x) / max(track.w, 1.0)
        self.fleet.set_latency(
            LATENCY_MIN + float(np.clip(t, 0.0, 1.0)) * (LATENCY_MAX - LATENCY_MIN)
        )

    def _on_cursor(self, window, xpos, ypos) -> None:
        dx = xpos - self.last_x
        dy = ypos - self.last_y
        self.last_x, self.last_y = xpos, ypos

        if self.dragging_slider:
            self._slider_set_from_x(xpos)
            return

        # Orbit: LMB (not shift) or RMB
        orbit = (self.button_left and not self.shift_down) or self.button_right
        pan = self.button_middle or (self.button_left and self.shift_down)

        if orbit:
            self.cam.azimuth -= 0.25 * dx
            self.cam.elevation = float(
                np.clip(self.cam.elevation - 0.25 * dy, -89.0, 89.0)
            )
        elif pan:
            # Pan in the lookat plane; scale with distance for the 10x map
            scale = self.cam.distance * 0.0018
            az = math.radians(self.cam.azimuth)
            right = np.array([math.cos(az), math.sin(az), 0.0])
            forward = np.array([-math.sin(az), math.cos(az), 0.0])
            self.cam.lookat -= right * dx * scale
            self.cam.lookat += forward * dy * scale

    def _on_scroll(self, window, xoff, yoff) -> None:
        # Smooth zoom across overview <-> close-up scales on the large arena
        factor = 1.0 - 0.08 * yoff
        self.cam.distance = float(np.clip(self.cam.distance * factor, 3.0, 160.0))

    # --- rendering ----------------------------------------------------------

    def _window_size(self) -> Tuple[int, int]:
        return glfw.get_window_size(self.window)

    def _framebuffer_size(self) -> Tuple[int, int]:
        return glfw.get_framebuffer_size(self.window)

    def _dpi_scale(self) -> Tuple[float, float]:
        """Framebuffer / window scale (Retina / HiDPI)."""
        win_w, win_h = self._window_size()
        fb_w, fb_h = self._framebuffer_size()
        sx = fb_w / max(win_w, 1)
        sy = fb_h / max(win_h, 1)
        return sx, sy

    def _draw_ui(self, fb_w: int, fb_h: int, pip_w_fb: int) -> None:
        """
        Draw the top-left HUD panel: telemetry, rover buttons, latency slider.

        All overlay strings are pure ASCII (MuJoCo bitmap fonts lack Unicode).
        Widget hit-boxes stay in window coords; drawing uses HiDPI scale.
        """
        scale_x, scale_y = self._dpi_scale()
        self.widgets, status, panel = build_hud_layout(self.fleet, self.cam.follow)

        # 1) Semi-transparent dark panel covering telemetry + controls
        panel_fb = _win_to_fb_rect(panel, fb_h, scale_x, scale_y)
        mujoco.mjr_rectangle(panel_fb, 0.04, 0.05, 0.07, 0.72)

        # 2) Telemetry key/value block at top-left of the panel
        #    Use a viewport clipped to the status region so later overlays in
        #    button/slider viewports cannot collide with these lines.
        status_h = int(round((HUD_MARGIN + HUD_STATUS_LINES * HUD_LINE_H) * scale_y))
        status_vp = mujoco.MjrRect(
            panel_fb.left,
            panel_fb.bottom + panel_fb.height - status_h,
            panel_fb.width,
            status_h,
        )
        lines1 = "\n".join(s[0] for s in status)
        lines2 = "\n".join(s[1] for s in status)
        mujoco.mjr_overlay(
            mujoco.mjtFontScale.mjFONTSCALE_150,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            status_vp,
            lines1,
            lines2,
            self.ctx,
        )

        # 3) Rover selector + Auto Wander buttons
        for w in self.widgets:
            if w.kind not in ("rover", "auto"):
                continue
            rect = _win_to_fb_rect(w, fb_h, scale_x, scale_y)
            if w.kind == "rover":
                active = w.value == self.fleet.selected
                if active:
                    mujoco.mjr_rectangle(rect, 0.10, 0.55, 0.45, 0.90)
                else:
                    mujoco.mjr_rectangle(rect, 0.14, 0.16, 0.20, 0.82)
            else:
                auto_on = self.fleet.rovers[self.fleet.selected].cmd.mode == "AUTO"
                if auto_on:
                    mujoco.mjr_rectangle(rect, 0.12, 0.40, 0.55, 0.90)
                else:
                    mujoco.mjr_rectangle(rect, 0.40, 0.22, 0.12, 0.85)
            # Label centered in the button via a tight overlay viewport
            mujoco.mjr_overlay(
                mujoco.mjtFontScale.mjFONTSCALE_100,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                rect,
                w.label,
                "",
                self.ctx,
            )

        # 4) Latency slider track + fill + knob; readout text to the RIGHT
        track = next(w for w in self.widgets if w.kind == "slider_track")
        track_fb = _win_to_fb_rect(track, fb_h, scale_x, scale_y)
        mujoco.mjr_rectangle(track_fb, 0.16, 0.18, 0.22, 0.88)
        t = (self.fleet.latency_s - LATENCY_MIN) / (LATENCY_MAX - LATENCY_MIN + 1e-9)
        fill_w = max(1, int(round(track_fb.width * t)))
        fill = mujoco.MjrRect(track_fb.left, track_fb.bottom, fill_w, track_fb.height)
        mujoco.mjr_rectangle(fill, 0.12, 0.78, 0.88, 0.95)

        knob = next(w for w in self.widgets if w.kind == "slider_knob")
        knob_fb = _win_to_fb_rect(knob, fb_h, scale_x, scale_y)
        mujoco.mjr_rectangle(knob_fb, 0.95, 0.95, 0.98, 1.0)

        # Readout sits to the right of the track (never under the handle)
        readout_x = track.x + track.w + 14.0
        readout_w = max(40.0, panel.w - (readout_x - panel.x) - HUD_MARGIN)
        readout = UIRect(readout_x, track.y - 2.0, readout_w, 22.0, "", "label")
        readout_fb = _win_to_fb_rect(readout, fb_h, scale_x, scale_y)
        mujoco.mjr_overlay(
            mujoco.mjtFontScale.mjFONTSCALE_100,
            mujoco.mjtGridPos.mjGRID_TOPLEFT,
            readout_fb,
            f"Latency: {self.fleet.latency_s:.2f}s "
            f"[{LATENCY_MIN:.1f}s - {LATENCY_MAX:.1f}s] ([ / ])",
            "",
            self.ctx,
        )

        # 5) Compact bottom-left help (two short lines), clear of the PiP inset
        help_max_w = max(80, fb_w - pip_w_fb - 28)
        help_vp = mujoco.MjrRect(8, 8, help_max_w, 48)
        mujoco.mjr_overlay(
            mujoco.mjtFontScale.mjFONTSCALE_100,
            mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
            help_vp,
            "WASD | 1-3/Tab select | Space auto | [/] latency",
            "C follow | R reset | LMB/RMB orbit | MMB pan | Scroll zoom",
            self.ctx,
        )

    def _render_scene_to(
        self,
        scn: mujoco.MjvScene,
        camera: mujoco.MjvCamera,
        viewport: mujoco.MjrRect,
        *,
        clear_depth_only: bool = False,
        boost_headlight: bool = False,
    ) -> None:
        """
        Update scene from ``camera``, append VISOR geoms, render into viewport.

        When ``clear_depth_only`` is True (PiP pass), clear only the depth buffer
        inside the scissor region so the main-scene color buffer is preserved
        outside the inset while the pilot camera can depth-test correctly.

        ``boost_headlight`` temporarily raises the MuJoCo headlight so the Pilot
        Cam remains readable under lunar south-pole low-angle sun / deep shadow.
        """
        saved_amb = saved_dif = None
        if boost_headlight:
            saved_amb = np.array(self.model.vis.headlight.ambient, copy=True)
            saved_dif = np.array(self.model.vis.headlight.diffuse, copy=True)
            self.model.vis.headlight.ambient[:] = (0.32, 0.32, 0.36)
            self.model.vis.headlight.diffuse[:] = (0.70, 0.68, 0.60)

        try:
            mujoco.mjv_updateScene(
                self.model,
                self.data,
                self.opt,
                self.pert,
                camera,
                mujoco.mjtCatBit.mjCAT_ALL,
                scn,
            )
            populate_overlay_geoms(
                scn,
                self.model,
                self.data,
                self.fleet,
                self.ray_cache,
                self.rock_ids,
                self.traj_cache,
            )
            if clear_depth_only:
                try:
                    from OpenGL.GL import (
                        GL_DEPTH_BUFFER_BIT,
                        GL_SCISSOR_TEST,
                        glClear,
                        glEnable,
                        glDisable,
                        glScissor,
                    )

                    glEnable(GL_SCISSOR_TEST)
                    glScissor(
                        viewport.left, viewport.bottom, viewport.width, viewport.height
                    )
                    glClear(GL_DEPTH_BUFFER_BIT)
                    glDisable(GL_SCISSOR_TEST)
                except Exception:
                    pass
            mujoco.mjr_render(viewport, scn, self.ctx)
        finally:
            if saved_amb is not None:
                self.model.vis.headlight.ambient[:] = saved_amb
                self.model.vis.headlight.diffuse[:] = saved_dif

    def run(self) -> None:
        sim_steps = 8
        last_log = time.time()
        # Upload procedural heightfield to GPU once
        mujoco.mjr_uploadHField(self.model, self.ctx, 0)

        while self._running and not glfw.window_should_close(self.window):
            step_start = time.time()

            self.fleet.update(self.model, self.data, self.ray_cache)
            self.fleet.write_controls(self.model, self.data)
            for _ in range(sim_steps):
                mujoco.mj_step(self.model, self.data)

            self._update_follow()
            self._apply_cam_to_mj()
            self._update_pilot_camera()

            fb_w, fb_h = self._framebuffer_size()
            # --- Pass 1: full-window exocentric overview ---
            main_vp = mujoco.MjrRect(0, 0, fb_w, fb_h)
            mujoco.mjr_setBuffer(mujoco.mjtFramebuffer.mjFB_WINDOW, self.ctx)
            self._render_scene_to(self.scn, self.mj_cam, main_vp)

            # --- Pass 2: bottom-right Pilot Cam inset (after main, depth-only clear) ---
            pip_w, pip_h = int(fb_w * 0.28), int(fb_h * 0.26)
            margin = 16
            pip_vp = mujoco.MjrRect(fb_w - pip_w - margin, margin, pip_w, pip_h)
            border = 3
            border_rect = mujoco.MjrRect(
                pip_vp.left - border,
                pip_vp.bottom - border,
                pip_vp.width + 2 * border,
                pip_vp.height + 2 * border,
            )
            mujoco.mjr_rectangle(border_rect, 0.15, 0.85, 0.75, 1.0)
            self._render_scene_to(
                self.scn_pip,
                self.pilot_cam,
                pip_vp,
                clear_depth_only=True,
                boost_headlight=True,
            )
            # Label inside the top-left of the PiP box (ASCII only)
            mujoco.mjr_overlay(
                mujoco.mjtFontScale.mjFONTSCALE_100,
                mujoco.mjtGridPos.mjGRID_TOPLEFT,
                pip_vp,
                f"PILOT CAM - ROVER {self.fleet.selected + 1}",
                "",
                self.ctx,
            )

            # --- Pass 3: HUD on top of both viewports ---
            self._draw_ui(fb_w, fb_h, pip_w)

            glfw.swap_buffers(self.window)
            glfw.poll_events()

            elapsed = time.time() - step_start
            target = self.model.opt.timestep * sim_steps
            if elapsed < target:
                time.sleep(target - elapsed)

            now = time.time()
            if now - last_log > 2.5:
                sel = self.fleet.rovers[self.fleet.selected]
                print(
                    f"[VISOR] rover={sel.index+1} mode={sel.cmd.mode:6s} "
                    f"speed={sel.speed:.2f} min_rng={sel.min_range:.2f} "
                    f"latency={self.fleet.latency_s:.2f}s follow={self.cam.follow}"
                )
                last_log = now

        glfw.destroy_window(self.window)
        glfw.terminate()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    rng = np.random.default_rng(42)
    n_rovers = N_ROVERS_DEFAULT

    print("=" * 68)
    print(" VISOR - Visual Intelligence and Spatial Overlays for Robotic-control")
    print(" Lunar South Pole Phase 1 Prototype  |  SpaceOps 2027")
    print("=" * 68)

    model, load_note = load_model(n_rovers, rng)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    print(f" Scene: {load_note}")
    print(f" Gravity: {model.opt.gravity}")
    print(
        f" Arena: {2*TERRAIN_HALF_X:.0f}m x {2*TERRAIN_HALF_Y:.0f}m  "
        f"|  HField {HFIELD_NROW}x{HFIELD_NCOL}  |  Rovers: {n_rovers}"
    )
    print(
        " Controls: click HUD buttons | WASD | 1/2/3/Tab | Space | [/] latency | C/R camera"
    )
    print("-" * 68)

    fleet = FleetController(n_rovers, rng)
    app = VisorApp(model, data, fleet)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())