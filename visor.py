#!/usr/bin/env python3
"""
VISOR - Visual Intelligence and Spatial Overlays for Robotic-control
====================================================================
Phase 1 MuJoCo prototyping testbed for planetary multi-robot supervisory
control with spatial affordance overlays (SpaceOps 2027).

Note: This script serves as the Dec 2026 Phase 1 sandbox for UI/UX prototyping,
synthetic rollout generation, and verifying the `forecasting/` Python API
before migrating to Space Teams PRO (Unreal/Chaos Physics + SpaceTeamsROS).

Runtime dependencies: ONLY ``mujoco`` and ``numpy`` (the optional
``forecasting.VISORPredictor`` seam is imported lazily and falls back to the
pure-NumPy analytical predictors below when PyTorch / weights are absent).

Run:
    python visor.py                                  # wander (3-rover patrol)
    python visor.py --scenario trailer --auto-demo   # Scenario A
    python visor.py --scenario crane --auto-demo     # Scenario B
    python visor.py --scenario crane --headless-smoke 1000 --auto-demo --record-rollout
    python visor.py --capture-screenshots verification_artifacts

Scenarios:
    wander    3-rover 100 m x 100 m lunar south-pole arena (default)
    trailer   Scenario A - unpressurized carrier trailer backing onto a bermed pad
    crane     Scenario B - lander-mounted LSMS-style crane offloading onto a carrier

Controls (also mirrored by on-screen HUD widgets):
    F1 / F2 / F3  Switch scenario (or click [ Wander ] / [ Scen A ] / [ Scen B ])
    1 / 2 / 3     Select rover (or click [ Rover N ] buttons);  Tab cycles
    W A S D       Manual teleoperation (hold keys; S reverses)
    Space         Brake. Wander: return to AUTO WANDER. Trailer/Crane: HOLD
    [ / ]         Step Earth-Moon round-trip latency -/+ 0.25 s (0 - 8 s slider)
    B             Toggle [ VISOR: ON ] / [ BASELINE ] (3D affordances on/off)
    T             Toggle [ Delay: PREVIEW ] / [ Delay: SIM ] (real command delay)
    L             Start / stop & log a trial (Shift+L in every scenario; in
                  the crane scenario bare L is boom slew)
    G             Start / stop 10 Hz rollout CSV recording
    V             Trailer: toggle Pilot Cam forward mast <-> rear hitch cam
    J / L         Crane boom slew (left / right)
    U / O         Crane boom luff (up / down)
    I / K         Crane hoist reel in / out
    C             Toggle smooth camera follow on selected rover
    R             Reset exocentric overview camera
    LMB / RMB     Orbit azimuth & elevation (outside UI widgets)
    MMB / Shift+LMB   Pan across the arena
    Scroll        Zoom

Picture-in-Picture: bottom-right "PILOT CAM" shows the selected rover's
forward mast view (trailer: optional rear hitch cam; crane: boom-tip cam)
with the same VISOR overlays as the overview.
"""

from __future__ import annotations

import argparse
import bisect
import collections
import csv
import math
import re
import struct
import sys
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import mujoco
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "MuJoCo is required. Install with: pip install mujoco numpy"
    ) from exc

# Optional forecasting seam (PyTorch At-GRU + PINN). Never required: every
# consumer below falls back to the pure-NumPy analytical predictors.
try:  # pragma: no cover - optional dependency
    from forecasting import VISORPredictor  # type: ignore
except Exception:  # ImportError, missing torch, CUDA init failure, ...
    VISORPredictor = None  # type: ignore


# =============================================================================
# SpaceOps 2027 - Architectural Milestones & Integration Hooks
# =============================================================================
#
# Phase 1 (Dec 2026 MVP - Current MuJoCo Sandbox)
# -----------------------------------------------
# Self-contained MuJoCo lunar south-pole testbed with procedural heightfield
# regolith, rock/boulder obstacles, six-wheel chassis + arm placeholders,
# mj_ray rangefinder fans, kinematic forward rollout corridors, dynamic
# keep-out envelopes, HUD overlay, and WASD supervisory override.
#
# DONE(P1-UI): Baseline vs. VISOR toggle (B), PREVIEW vs. SIM command delay
#              (T), trial CSV logging (L) per SCHEMA.md Section 4.
# DONE(P1-SCENARIOS): Scenario A articulated carrier trailer (hitch_angle)
#              and Scenario B lander crane with <spatial> tendon hoist
#              (sway_x, sway_y, hoist_tension) + 10 Hz rollout export (G).
#
# Phase 1B / 2A - Standalone `forecasting/` Engine (At-GRU + PINN)
# ----------------------------------------------------------------
# TODO(ML-ATGRU): `VISORPredictor` is consumed through `Forecaster` below.
#                 The 50-step (5.0 s @ 10 Hz) SCHEMA.md telemetry window is
#                 already maintained by `VisorSim.telemetry_window`.
# TODO(ML-PINN):  Replace `predict_trailer_kinematic` / `predict_pendulum`
#                 with AJ's PINN-constrained forecasts (hitch + sway).
# TODO(ML-CUDA):  Keep inference behind `VISORPredictor.predict()` so Yotam can
#                 swap in `torch.compile` / custom A100 kernels.
#
# Phase 2B (Jan 2027) - Space Teams PRO (STP) & SpaceTeamsROS Migration
# ---------------------------------------------------------------------
# TODO(STP-ROS):  Replace `CommandDelayBuffer` with the ROS 2 Latency &
#                 Comm-Loss Node (0 s, 2.6 s, 4.0 s, 6.0-8.0 s RTT).
# TODO(STP-CRANE): Port the tendon-limit hoist to `UPhysicsConstraintComponent`
#                  + `UCableComponent`.
# TODO(STP-UI):   Port the overlay draw calls in `populate_overlay_geoms`.
#
# =============================================================================


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent
MOONBOT_DIR = ROOT / "assets" / "moonbot"
SCHEMA_PATH = ROOT / "SCHEMA.md"
DATA_DIR = ROOT / "data"
TRIALS_CSV = DATA_DIR / "trials" / "trials.csv"
ROLLOUT_DIR = DATA_DIR / "rollouts"

LUNAR_GRAVITY = (0.0, 0.0, -1.62)
G_LUNAR = 1.62
N_ROVERS_DEFAULT = 3

SCENARIOS = ("wander", "trailer", "crane")
SCENARIO_BUTTONS = {
    "wander": "Wander",
    "trailer": "Scen A: Trailer",
    "crane": "Scen B: Crane",
}
SCENARIO_TITLES = {
    "wander": "Wander - 3-rover patrol",
    "trailer": "A - Trailer backing",
    "crane": "B - Crane offload",
}

# Physics / control timing. One "frame" = one control tick = SUBSTEPS physics
# steps. 10 x 2 ms = 20 ms, so the 10 Hz SCHEMA.md sample clock is exactly
# every 5 frames (no timestamp jitter).
PHYS_DT = 0.002
SUBSTEPS = 10
FRAME_DT = PHYS_DT * SUBSTEPS
ROLLOUT_DT = 0.10
FRAMES_PER_SAMPLE = int(round(ROLLOUT_DT / FRAME_DT))
WINDOW_STEPS = 50  # SCHEMA.md lookback L

# 10x surface area arena (100 m x 100 m, half-size 50 m)
TERRAIN_HALF_X = 50.0
TERRAIN_HALF_Y = 50.0
HFIELD_NROW = 384  # 0.26 m cells: smooth berm / pad blends without facets
HFIELD_NCOL = 384
HFIELD_PEAK = 2.4  # vertical scale (meters) for elevation in [0, 1]
REGOLITH_TEX_RES = 2048  # procedural albedo, mapped 1:1 onto the 100 m arena (~5 cm/px)

# Wheel geometry shared by spawn grounding (chassis -> wheel bottom = 0.38 m)
WHEEL_Z = -0.22
SETTLE_S = 0.40    # silent pre-roll so t = 0 starts in contact (imu_az ~ +1.62)

# Wander construction / landing zone (regolith berms surround this pad)
PAD_CENTER = np.array([8.0, -6.0], dtype=np.float64)
PAD_HALF = 4.5

TRAJ_HORIZON_S = 5.0
TRAJ_DT = 0.10
RAY_COUNT = 11
RAY_FAN_DEG = 75.0
RAY_MAX_DIST = 8.0
RAY_WARN_DIST = 3.5   # rays only warm to amber / red below this range
RAY_SEGMENTS = 6      # alpha-gradient segments per ray

WHEEL_SPEED = 6.5
TURN_RATE = 3.8
AUTO_CRUISE = 4.2
WAYPOINT_REACH = 1.8
HAZARD_STOP = 1.0
HAZARD_SLOW = 2.5
WANDER_TURN_GAIN = 3.0  # wheel-speed differential per unit heading error
AUTO_WHEEL_ACCEL = 6.0  # rad/s^2 wheel-speed ramp limit in AUTO wander

# Skid-steer geometry + empirical slip calibration (measured on lunar regolith
# in this sandbox: see `--calibrate`).
WHEEL_R = 0.16
HALF_TRACK = 0.48
SKID_KV = 0.85  # achieved / ideal forward speed
SKID_KW = 0.10  # achieved / ideal yaw rate (6-wheel skid scrub)
MAN_V = 0.60    # m/s for held W/S
MAN_W = 0.25    # rad/s for held A/D
WHEEL_CMD_MAX = 25.0

# Earth-Moon round-trip latency UI (seconds); full SCHEMA.md sweep.
LATENCY_DEFAULT = 2.6
LATENCY_MIN = 0.0
LATENCY_MAX = 8.0
LATENCY_STEP = 0.25

# Scenario A - articulated carrier trailer (rover-frame geometry)
HITCH_X = -0.90        # hitch behind rover center (off-axle hitch M)
HITCH_Z = -0.04
TRAILER_L = 1.30       # hitch -> effective (tandem) axle center
TRAILER_HALF_W = 0.72  # outer half-width incl. wheels (swept corridor)
TRAILER_BED = (0.85, 0.55, 0.035)
TRAILER_MODULE_R = 0.40
TRAILER_MODULE_HL = 0.72
HITCH_LIMIT = 1.15
HITCH_PITCH_LIMIT = 0.35
HITCH_AMBER_DEG = 30.0
HITCH_RED_DEG = 45.0      # SCHEMA.md Sec. 4 jackknife boundary breach
HITCH_GAUGE_AMBER = 25.0  # hitch arc gauge: green < 25 < amber < 35 < red
HITCH_GAUGE_RED = 35.0
TRAILER_HATCH_OFF = TRAILER_MODULE_HL + 0.04  # trailer center -> module hatch face

# Scenario A docking tolerances (habitat airlock alignment gate)
DOCK_LAT_TOL = 0.35
DOCK_YAW_TOL_DEG = 8.0
DOCK_GAP_TOL = 0.25

# Scenario B - lander crane
LANDER_XY = (-2.2, 0.0)
CRANE_TURRET_Z = 2.27   # turret joint above lander base (ground)
CRANE_BOOM_Z = 0.30     # boom pivot above turret
BOOM_LEN = 4.6
BOOM_TIP_DROP = 0.10
BOOM_PITCH0 = 0.50
BOOM_YAW0 = -0.55       # staging-pad slew angle (payload pickup)
BOOM_YAW_CARRIER = 0.0  # carrier drop slew angle
BOOM_YAW_RANGE = (-3.0, 3.0)
BOOM_PITCH_RANGE = (0.10, 1.20)
CABLE_RANGE = (0.80, 4.00)
PAYLOAD_R = 0.38
PAYLOAD_HH = 0.48
PAYLOAD_TOP = 0.52      # sling lug plane above payload COM
PAYLOAD_MASS = 40.0
HOOK_MASS = 3.0         # hook block + sheave + spreader + slings
HOOK_ABOVE_COM = 1.45   # cable attach (hook eye) above payload COM when latched
STAGE_H = 0.40          # lander cargo staging platform height
STAGE_HALF = 0.62
CARRIER_BED = (0.95, 0.65, 0.03)
CARRIER_BED_Z = 0.19
CHOCK_SAFE = (0.42, 0.20)  # payload-center region that stays inside the bed chocks
SLEW_RATE = 0.12        # rad/s manual
LUFF_RATE = 0.06        # rad/s manual
HOIST_RATE = 0.25       # m/s manual
HOIST_ACCEL = 0.50      # m/s^2 ramp (keeps cable taut under 1.62 m/s^2)
HOIST_TENSION_LIMIT = 120.0  # N (~1.7 g-load of the 43 kg module + rig, lunar)
SWAY_AMBER_DEG = 8.0
SWAY_RED_DEG = 14.0
HOIST_DRUM_R = 0.06
HOIST_KP = 40000.0       # N/m cable servo stiffness (~5 Hz vertical mode)
HOIST_KV = 1800.0        # N*s/m (zeta ~0.7)

# Trial metrics
IDLE_SPEED = 0.05
ROCK_KEEPOUT_MARGIN = 0.9
BERM_KEEPOUT = 1.0

WINDOW_W = 1600
WINDOW_H = 960

# GLFW key codes (numeric so headless runs never import GLFW)
KEY_SPACE = 32
KEY_TAB = 258
KEY_ESCAPE = 256
KEY_LBRACKET = 91
KEY_RBRACKET = 93
KEY_F1, KEY_F2, KEY_F3 = 290, 291, 292
KEY_LSHIFT, KEY_RSHIFT = 340, 344
MOD_SHIFT = 0x0001


def K(ch: str) -> int:
    """GLFW key code of a printable key (GLFW uses uppercase ASCII)."""
    return ord(ch.upper())


# SCHEMA.md Sections 2.1 / 2.2 / 2.3 (verbatim column order)
CORE_COLUMNS = [
    "timestamp", "rtt_ms", "x", "y", "z", "roll", "pitch", "yaw",
    "vx", "vy", "wz", "u_v_cmd", "u_w_cmd", "track_err_v",
    "imu_ax", "imu_ay", "imu_az", "imu_wx", "imu_wy", "imu_wz",
    "terrain_pitch", "terrain_roll", "wheel_slip", "wheel_torque",
    "motor_current", "motor_temp",
]
TRAILER_COLUMNS = ["hitch_angle", "trailer_x", "trailer_y", "trailer_yaw"]
CRANE_COLUMNS = [
    "boom_yaw", "boom_pitch", "cable_length", "payload_x", "payload_y",
    "payload_z", "sway_x", "sway_y", "sway_vx", "sway_vy", "hoist_tension",
    "hoist_current", "hoist_temp",
]
ROLLOUT_COLUMNS = CORE_COLUMNS + TRAILER_COLUMNS + CRANE_COLUMNS
# SCHEMA.md Section 4 (verbatim)
TRIAL_COLUMNS = [
    "trial_id", "operator_id", "scenario", "mode", "rtt_ms",
    "completion_time_s", "idle_wait_pct", "boundary_breaches",
    "limit_breaches", "nasa_tlx",
]


# ---------------------------------------------------------------------------
# Small math helpers
# ---------------------------------------------------------------------------

def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def rot_z(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def frame_from_z(zaxis: np.ndarray) -> np.ndarray:
    """Rotation matrix (columns = local axes) whose local +Z is ``zaxis``."""
    z = np.asarray(zaxis, dtype=np.float64)
    z = z / (np.linalg.norm(z) + 1e-12)
    a = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(a, z)
    x /= np.linalg.norm(x) + 1e-12
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def euler_zyx(mat: np.ndarray) -> Tuple[float, float, float]:
    """(roll, pitch, yaw) of a body rotation matrix (ZYX convention)."""
    yaw = math.atan2(mat[1, 0], mat[0, 0])
    pitch = math.asin(float(np.clip(-mat[2, 0], -1.0, 1.0)))
    roll = math.atan2(mat[2, 1], mat[2, 2])
    return roll, pitch, yaw


def yaw_from_mat(mat: np.ndarray) -> float:
    return float(math.atan2(mat[1, 0], mat[0, 0]))


def wheels_to_vw(left: float, right: float) -> Tuple[float, float]:
    """Wheel-speed command (rad/s) -> achieved (v [m/s], wz [rad/s]) estimate."""
    v = WHEEL_R * 0.5 * (left + right) * SKID_KV
    w = WHEEL_R * (right - left) / (2.0 * HALF_TRACK) * SKID_KW
    return v, w


def vw_to_wheels(v: float, w: float) -> Tuple[float, float]:
    mean = v / (WHEEL_R * SKID_KV)
    diff = w * 2.0 * HALF_TRACK / (WHEEL_R * SKID_KW)
    left = float(np.clip(mean - 0.5 * diff, -WHEEL_CMD_MAX, WHEEL_CMD_MAX))
    right = float(np.clip(mean + 0.5 * diff, -WHEEL_CMD_MAX, WHEEL_CMD_MAX))
    return left, right


def _lerp_rgba(a: Sequence[float], b: Sequence[float], t: float) -> List[float]:
    t = float(np.clip(t, 0.0, 1.0))
    return [a[i] + (b[i] - a[i]) * t for i in range(4)]


def risk_rgba(level: float, alpha: float = 0.6) -> List[float]:
    """0 -> green, 1 -> amber, 2 -> red."""
    green = (0.15, 0.95, 0.35, alpha)
    amber = (1.0, 0.70, 0.10, alpha)
    red = (1.0, 0.15, 0.10, alpha)
    if level <= 1.0:
        return _lerp_rgba(green, amber, level)
    return _lerp_rgba(amber, red, level - 1.0)


def hitch_risk_level(psi_abs_deg: float) -> float:
    if psi_abs_deg < HITCH_AMBER_DEG:
        return max(0.0, (psi_abs_deg - 20.0) / 10.0) * 0.6
    if psi_abs_deg < HITCH_RED_DEG:
        return 1.0 + 0.6 * (psi_abs_deg - HITCH_AMBER_DEG) / (HITCH_RED_DEG - HITCH_AMBER_DEG)
    return 2.0


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class RoverCommand:
    """Skid-steer wheel-speed command (rad/s) and control mode."""

    left: float = 0.0
    right: float = 0.0
    mode: str = "AUTO"  # AUTO | MANUAL | HOLD | DEMO


@dataclass
class OperatorInput:
    """One tick of operator intent (keyboard / HUD), routed via the delay buffer."""

    drive_active: bool = False
    v: float = 0.0
    w: float = 0.0
    slew: float = 0.0   # rad/s
    luff: float = 0.0   # rad/s
    hoist: float = 0.0  # m/s (+ = pay out / lower)

    @property
    def crane_active(self) -> bool:
        return abs(self.slew) + abs(self.luff) + abs(self.hoist) > 1e-9

    @property
    def any_active(self) -> bool:
        return self.drive_active or self.crane_active


@dataclass
class RoverState:
    """Runtime pose / sensing snapshot for one rover in the fleet."""

    index: int
    body_name: str
    waypoint: np.ndarray
    variant: str = "std"  # std | tractor | carrier
    cmd: RoverCommand = field(default_factory=RoverCommand)
    speed: float = 0.0
    v_body: float = 0.0
    min_range: float = RAY_MAX_DIST
    yaw: float = 0.0
    pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    mat: np.ndarray = field(default_factory=lambda: np.eye(3))
    # cached model ids
    body_id: int = -1
    lidar_site: int = -1
    imu_site: int = -1
    qpos_adr: int = -1
    qvel_adr: int = -1
    act_ids: List[int] = field(default_factory=list)
    act_sides: List[str] = field(default_factory=list)
    wheel_dofs: List[int] = field(default_factory=list)
    acc_adr: int = -1
    gyro_adr: int = -1


@dataclass
class UIRect:
    """Axis-aligned HUD widget in framebuffer pixel coordinates (origin top-left)."""

    x: float
    y: float
    w: float
    h: float
    label: str
    kind: str
    value: int = -1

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


@dataclass
class ScenarioWorld:
    """Everything a scenario builder hands to the simulation."""

    name: str
    xml: str
    elevation: Optional[np.ndarray]  # set later for wander (RNG order)
    n_rovers: int
    camera: CameraState
    berms: List[Tuple[float, float, float, float]] = field(default_factory=list)
    rover_spawns: List[Tuple[float, float, float]] = field(default_factory=list)
    pad_level: float = 0.0


# ---------------------------------------------------------------------------
# Terrain generation (hills, craters, berms)
# ---------------------------------------------------------------------------

def generate_heightfield(nrow: int, ncol: int, rng: np.random.Generator) -> np.ndarray:
    """
    Procedural lunar south-pole regolith elevation map normalized to [0, 1]
    (wander arena; unchanged from the Phase 1 sandbox).

    Layers (in normalized map coords x,y in [-1, 1]):
      1. Rolling hills / ridges - multi-frequency sinusoids.
      2. Impact craters - Gaussian bowls with raised ejecta rims.
      3. Regolith berms - linear protective mounds around the landing pad.
      4. Fine-scale noise - micro-roughness for wheel contact variety.
    """
    y = np.linspace(-1.0, 1.0, nrow)
    x = np.linspace(-1.0, 1.0, ncol)
    xx, yy = np.meshgrid(x, y)

    h = 0.22 * np.sin(1.8 * xx) * np.cos(1.4 * yy)
    h += 0.14 * np.sin(3.4 * xx + 0.6) * np.sin(2.8 * yy - 0.3)
    h += 0.08 * np.sin(6.2 * xx) * np.cos(5.5 * yy)
    h += 0.05 * np.sin(2.1 * (xx + yy)) * np.cos(1.7 * (xx - yy))

    for _ in range(28):
        cx, cy = rng.uniform(-0.92, 0.92, size=2)
        radius = rng.uniform(0.04, 0.18)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        bowl = -np.exp(-((dist / radius) ** 2))
        rim = 0.40 * np.exp(-(((dist - radius * 0.88) / (radius * 0.22)) ** 2))
        h += (0.18 + 0.12 * rng.random()) * (bowl + rim)

    pad_nx = PAD_CENTER[0] / TERRAIN_HALF_X
    pad_ny = PAD_CENTER[1] / TERRAIN_HALF_Y
    pad_hx = PAD_HALF / TERRAIN_HALF_X
    pad_hy = PAD_HALF / TERRAIN_HALF_Y
    berm_half = 0.035

    def _berm_segment(x0, y0, x1, y1, width):
        nonlocal h
        vx, vy = x1 - x0, y1 - y0
        seg_len2 = vx * vx + vy * vy + 1e-12
        t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / seg_len2, 0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        h += 0.28 * np.exp(-((d / width) ** 2))

    x_l, x_r = pad_nx - pad_hx, pad_nx + pad_hx
    y_b, y_t = pad_ny - pad_hy, pad_ny + pad_hy
    _berm_segment(x_l, y_b, x_r, y_b, berm_half)
    _berm_segment(x_l, y_t, x_r, y_t, berm_half)
    _berm_segment(x_l, y_b, x_l, y_t, berm_half)
    _berm_segment(x_r, y_b, x_r, y_b + 0.55 * (y_t - y_b), berm_half)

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

    # Micro-roughness, low-passed so adjacent cells never form jagged facets.
    h += 0.02 * _normalized(gaussian_blur(rng.standard_normal((nrow, ncol)), 1.2))
    h = gaussian_blur(h, 0.8)
    h = (h - h.min()) / (np.ptp(h) + 1e-8)
    return h.astype(np.float32)


def _gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / max(sigma, 1e-6)) ** 2)
    return k / k.sum()


def gaussian_blur(a: np.ndarray, sigma: float, wrap: bool = False) -> np.ndarray:
    """Separable Gaussian blur in pure NumPy (edge-clamped or periodic)."""
    if sigma <= 0:
        return np.asarray(a, dtype=np.float64)
    k = _gauss_kernel(sigma)
    r = len(k) // 2
    out = np.asarray(a, dtype=np.float64)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="wrap" if wrap else "edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for i, w in enumerate(k):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + n)
            acc += w * p[tuple(sl)]
        out = acc
    return out


def _normalized(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-9)


def _spectral_noise(rng: np.random.Generator, n: int, beta: float, kmin: float = 1.0) -> np.ndarray:
    """Seamless 1/f^beta fractal noise (multi-octave fBm) via inverse FFT, unit std."""
    fy = np.fft.fftfreq(n)[:, None] * n
    fx = np.fft.rfftfreq(n)[None, :] * n
    f = np.sqrt(fx * fx + fy * fy)
    amp = np.where(f >= kmin, 1.0 / np.maximum(f, 1e-6) ** (beta * 0.5), 0.0).astype(np.float32)
    spec = amp * (rng.standard_normal(amp.shape, dtype=np.float32)
                  + 1j * rng.standard_normal(amp.shape, dtype=np.float32))
    out = np.fft.irfft2(spec, s=(n, n)).astype(np.float32)
    return _normalized(out).astype(np.float32)


def generate_regolith_texture(elev01: np.ndarray, seed: int, res: int = REGOLITH_TEX_RES) -> np.ndarray:
    """
    Procedural lunar south-pole regolith albedo (uint8 RGB, res x res) in pure
    NumPy, draped 1:1 over the heightfield (texrepeat 1 1).

    Layers: dusty basalt-grey base, multi-octave fBm albedo mottling, crater rim /
    ejecta brightening and floor darkening from the heightfield curvature, fresh
    slope exposure, sub-grid craterlets, and fine-grain micro-speckle.
    Row 0 of the returned image maps to +Y (MuJoCo hfield texture convention).
    """
    rng = np.random.default_rng(seed + 7919)
    n = int(res)
    # Upsample elevation (meters) to texture resolution (bilinear).
    e = np.asarray(elev01, dtype=np.float32) * HFIELD_PEAK
    nr, nc = e.shape
    ys = np.linspace(0, nr - 1, n, dtype=np.float32)
    xs = np.linspace(0, nc - 1, n, dtype=np.float32)
    i0 = np.clip(ys.astype(np.int32), 0, nr - 2)
    j0 = np.clip(xs.astype(np.int32), 0, nc - 2)
    ty = (ys - i0)[:, None]
    tx = (xs - j0)[None, :]
    E = (e[i0][:, j0] * (1 - ty) * (1 - tx) + e[i0 + 1][:, j0] * ty * (1 - tx)
         + e[i0][:, j0 + 1] * (1 - ty) * tx + e[i0 + 1][:, j0 + 1] * ty * tx)
    cell = 2.0 * TERRAIN_HALF_X / (n - 1)
    gy, gx = np.gradient(E, cell)
    slope = np.sqrt(gx * gx + gy * gy)
    # Curvature at ~1.5 m scale: rims (convex) brighten, bowls darken.
    Es = gaussian_blur(E, 1.5 / cell).astype(np.float32)
    lap = (np.roll(Es, 1, 0) + np.roll(Es, -1, 0) + np.roll(Es, 1, 1) + np.roll(Es, -1, 1) - 4 * Es) / (cell * cell)
    curv = np.clip(-lap / 0.6, -1.0, 1.0)

    alb = 0.54 + 0.055 * _spectral_noise(rng, n, 3.2, kmin=2.0)     # large mottling
    alb += 0.030 * _spectral_noise(rng, n, 2.0, kmin=24.0)         # mid-scale grain
    alb += 0.050 * curv + 0.10 * np.clip(slope / 0.6, 0.0, 1.0)    # rims / fresh slopes
    # Sub-grid craterlets (0.3 - 2.5 m): dark floors with bright ejecta halos.
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    for _ in range(260):
        cx, cy = rng.uniform(0, n, size=2)
        r = float(np.exp(rng.uniform(np.log(0.3), np.log(2.5)))) / cell
        x0, x1 = int(max(0, cx - 3 * r)), int(min(n, cx + 3 * r + 1))
        y0, y1 = int(max(0, cy - 3 * r)), int(min(n, cy + 3 * r + 1))
        if x1 <= x0 or y1 <= y0:
            continue
        d = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy) / r
        alb[y0:y1, x0:x1] += (-0.07 * np.exp(-(d / 0.7) ** 2)
                              + 0.06 * np.exp(-((d - 1.05) / 0.25) ** 2)
                              + 0.02 * np.exp(-((d - 1.6) / 0.6) ** 2))
    del yy, xx
    alb += 0.035 * rng.standard_normal((n, n), dtype=np.float32)    # micro-speckle
    grains = rng.random((n, n), dtype=np.float32)
    alb += np.where(grains > 0.997, 0.16, 0.0) - np.where(grains < 0.003, 0.10, 0.0)
    alb = np.clip(alb, 0.18, 0.95)
    # Dusty basalt grey with a faint warm (highland) / cool (mare) tint drift.
    tint = 0.5 + 0.5 * np.tanh(_spectral_noise(rng, n, 3.6, kmin=1.5))
    base = np.stack([0.60 + 0.03 * tint, 0.585 + 0.015 * tint, 0.56 - 0.01 * tint], axis=-1)
    rgb = np.clip(alb[..., None] * base * 1.05, 0.0, 1.0)
    return np.flipud((rgb * 255.0 + 0.5).astype(np.uint8))


def _segment_distance(X, Y, x0, y0, x1, y1):
    vx, vy = x1 - x0, y1 - y0
    seg_len2 = vx * vx + vy * vy + 1e-12
    t = np.clip(((X - x0) * vx + (Y - y0) * vy) / seg_len2, 0.0, 1.0)
    return np.hypot(X - (x0 + t * vx), Y - (y0 + t * vy))


def generate_worksite_heightfield(
    nrow: int,
    ncol: int,
    rng: np.random.Generator,
    flat_rects: Sequence[Tuple[float, float, float, float, float]],
    berms: Sequence[Tuple[float, float, float, float]],
    base: float,
    berm_height: float = 0.50,
    berm_sigma: float = 0.80,
) -> np.ndarray:
    """
    Scenario A/B work-site terrain in world meters, normalized to [0, 1].

    Gentle rolling regolith + craters kept away from the work zone, a leveled
    (flattened) pad at ``base`` meters, and Gaussian regolith berms along the
    given segments (x0, y0, x1, y1).
    """
    xs = np.linspace(-TERRAIN_HALF_X, TERRAIN_HALF_X, ncol)
    ys = np.linspace(-TERRAIN_HALF_Y, TERRAIN_HALF_Y, nrow)
    X, Y = np.meshgrid(xs, ys)
    h = base + 0.22 * np.sin(X / 9.0 + 0.4) * np.cos(Y / 11.0)
    h += 0.12 * np.sin(X / 4.3) * np.sin(Y / 5.1 + 0.7)
    h += 0.05 * np.sin((X + Y) / 2.2)

    placed = 0
    attempts = 0
    while placed < 14 and attempts < 200:
        attempts += 1
        cx = rng.uniform(-TERRAIN_HALF_X + 6, TERRAIN_HALF_X - 6)
        cy = rng.uniform(-TERRAIN_HALF_Y + 6, TERRAIN_HALF_Y - 6)
        r = rng.uniform(2.0, 6.0)
        clear = True
        for (rx, ry, hx, hy, _blend) in flat_rects:
            if abs(cx - rx) < hx + r + 6.0 and abs(cy - ry) < hy + r + 6.0:
                clear = False
        if not clear:
            continue
        d = np.hypot(X - cx, Y - cy)
        depth = rng.uniform(0.35, 0.65)
        h += depth * (-np.exp(-((d / r) ** 2)) + 0.4 * np.exp(-(((d - 0.9 * r) / (0.25 * r)) ** 2)))
        placed += 1

    h += 0.03 * _normalized(gaussian_blur(rng.standard_normal((nrow, ncol)), 1.5))

    for (cx, cy, hx, hy, blend) in flat_rects:
        dx = np.maximum(np.abs(X - cx) - hx, 0.0)
        dy = np.maximum(np.abs(Y - cy) - hy, 0.0)
        d = np.hypot(dx, dy)
        w = np.clip(1.0 - d / blend, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        h = h * (1.0 - w) + base * w

    for (x0, y0, x1, y1) in berms:
        d = _segment_distance(X, Y, x0, y0, x1, y1)
        h += berm_height * np.exp(-((d / berm_sigma) ** 2))

    # Light final low-pass: keeps the leveled pad exact (constant stays constant)
    # while rounding the pad-pit / berm shoulders into smooth regolith slopes.
    h = gaussian_blur(h, 0.9)
    return np.clip(h / HFIELD_PEAK, 0.0, 1.0).astype(np.float32)


class TerrainMap:
    """Bilinear sampler of the MuJoCo heightfield (world meters)."""

    def __init__(self, elev01: np.ndarray):
        self.e = np.asarray(elev01, dtype=np.float64)
        self.nrow, self.ncol = self.e.shape

    def height(self, x: float, y: float) -> float:
        fx = (x + TERRAIN_HALF_X) / (2 * TERRAIN_HALF_X) * (self.ncol - 1)
        fy = (y + TERRAIN_HALF_Y) / (2 * TERRAIN_HALF_Y) * (self.nrow - 1)
        fx = float(np.clip(fx, 0.0, self.ncol - 1.000001))
        fy = float(np.clip(fy, 0.0, self.nrow - 1.000001))
        j, i = int(fx), int(fy)
        tx, ty = fx - j, fy - i
        e = self.e
        v = (
            e[i, j] * (1 - tx) * (1 - ty)
            + e[i, j + 1] * tx * (1 - ty)
            + e[i + 1, j] * (1 - tx) * ty
            + e[i + 1, j + 1] * tx * ty
        )
        return float(v * HFIELD_PEAK)

    def max_height(self, x: float, y: float, rx: float, ry: float) -> float:
        return max(
            self.height(x + dx, y + dy)
            for dx in (-rx, 0.0, rx)
            for dy in (-ry, 0.0, ry)
        )

    def slope(self, x: float, y: float, yaw: float) -> Tuple[float, float]:
        """(terrain_pitch, terrain_roll) in the body ZYX convention."""
        d = 0.35
        dzdx = (self.height(x + d, y) - self.height(x - d, y)) / (2 * d)
        dzdy = (self.height(x, y + d) - self.height(x, y - d)) / (2 * d)
        c, s = math.cos(yaw), math.sin(yaw)
        along = dzdx * c + dzdy * s
        lateral = -dzdx * s + dzdy * c
        # Nose-up = negative pitch in ZYX; left-side-up = positive roll.
        return -math.atan(along), math.atan(lateral)


# ---------------------------------------------------------------------------
# Rocks
# ---------------------------------------------------------------------------

def _rock_geoms_xml(rng: np.random.Generator, n_rocks: int = 40) -> str:
    """Scatter high-friction rock / boulder obstacles (wander; RNG order kept)."""
    chunks: List[str] = []
    for i in range(n_rocks):
        x = float(rng.uniform(-TERRAIN_HALF_X + 4.0, TERRAIN_HALF_X - 4.0))
        y = float(rng.uniform(-TERRAIN_HALF_Y + 4.0, TERRAIN_HALF_Y - 4.0))
        if abs(x) < 5.0 and abs(y) < 5.0:
            x += 8.0 * (1.0 if x >= 0 else -1.0)
        if abs(x - PAD_CENTER[0]) < PAD_HALF + 2.0 and abs(y - PAD_CENTER[1]) < PAD_HALF + 2.0:
            x += 10.0
        z = float(rng.uniform(0.35, 0.75))
        kind = int(rng.integers(0, 3))
        yaw = float(rng.uniform(0, math.pi))
        if kind == 0:
            dims = tuple(float(v) for v in rng.uniform(0.40, 1.1, size=3))
        elif kind == 1:
            dims = tuple(float(v) for v in rng.uniform(0.35, 1.0, size=3))
        else:
            dims = (0.45, 0.40, 0.60)
        chunks.append(_rock_body_xml(i, x, y, z, yaw, kind, dims))
    return "\n".join(chunks)


def _rock_body_xml(i, x, y, z, yaw, kind, dims) -> str:
    friction = "1.9 0.08 0.02"
    # Matte dark basalt (no specular glare): grey 0.22 - 0.32 with slight hue drift.
    g = 0.22 + 0.025 * (i % 5)
    rgba = f"{g + 0.012:.3f} {g:.3f} {g - 0.010:.3f} 1"
    mat = 'material="basalt"'
    a, b, c = dims
    if kind == 0:
        geoms = (
            f'<geom name="rock_{i}_g" type="ellipsoid" size="{a:.3f} {b:.3f} {c:.3f}" '
            f'rgba="{rgba}" {mat} friction="{friction}" condim="3" mass="55"/>'
        )
    elif kind == 1:
        geoms = (
            f'<geom name="rock_{i}_g" type="ellipsoid" size="{a:.3f} {b:.3f} {c * 0.8:.3f}" '
            f'rgba="{rgba}" {mat} friction="{friction}" condim="3" mass="48"/>'
            f'<geom name="rock_{i}_g2" type="box" size="{a * 0.62:.3f} {b * 0.62:.3f} {c * 0.62:.3f}" '
            f'euler="0.25 0.18 0.6" rgba="{rgba}" {mat} friction="{friction}" condim="3" mass="10"/>'
        )
    else:
        geoms = (
            f'<geom name="rock_{i}_g" type="ellipsoid" size="0.45 0.40 0.50" rgba="{rgba}" {mat} '
            f'friction="{friction}" condim="3" mass="40"/>'
            f'<geom name="rock_{i}_g2" type="ellipsoid" size="0.40 0.32 0.38" '
            f'pos="0.28 0.05 0.12" rgba="{rgba}" {mat} friction="{friction}" condim="3" mass="18"/>'
        )
    return (
        f'\n      <body name="rock_{i}" pos="{x:.3f} {y:.3f} {z:.3f}" euler="0 0 {yaw:.3f}">'
        f"\n        {geoms}\n      </body>"
    )


def _worksite_rocks_xml(
    rng: np.random.Generator,
    keep_clear: Sequence[Tuple[float, float, float, float]],
    n_rocks: int = 16,
) -> str:
    chunks = []
    placed = 0
    attempts = 0
    while placed < n_rocks and attempts < 400:
        attempts += 1
        x = float(rng.uniform(-TERRAIN_HALF_X + 4, TERRAIN_HALF_X - 4))
        y = float(rng.uniform(-TERRAIN_HALF_Y + 4, TERRAIN_HALF_Y - 4))
        if any(abs(x - cx) < hx + 4.0 and abs(y - cy) < hy + 4.0 for cx, cy, hx, hy in keep_clear):
            continue
        kind = int(rng.integers(0, 3))
        dims = tuple(float(v) for v in rng.uniform(0.35, 0.9, size=3))
        chunks.append(_rock_body_xml(placed, x, y, 0.5, float(rng.uniform(0, math.pi)), kind, dims))
        placed += 1
    # A few near-field boulders just outside the work zone so the rangefinder,
    # keep-out rings, and boundary-breach metric have something to react to.
    for (cx, cy, hx, hy) in keep_clear[:1]:
        for k, (dx, dy) in enumerate(((hx + 2.2, hy + 1.5), (-hx - 1.8, -hy - 2.0), (hx * 0.2, hy + 2.6))):
            chunks.append(
                _rock_body_xml(placed + k, cx + dx, cy + dy, 0.5, 0.4 * k, k % 2, (0.6, 0.5, 0.45))
            )
    return "\n".join(chunks)


# ---------------------------------------------------------------------------
# Rover MJCF - wheel axis convention (critical)
# ---------------------------------------------------------------------------
#
# Chassis frame: +X forward, +Y left, +Z up.
# Wheel hinge spins about the lateral axle: axis="0 1 0". MuJoCo cylinders have
# their long axis along +Z, so wheel geoms are rotated +90 deg about X
# (euler="1.5707963 0 0") to put the disc in the XZ plane.
#

def _trailer_xml() -> str:
    """Unpressurized 4-wheel flatbed trailer + habitat module (child of r0)."""
    bx, by, bz = TRAILER_BED
    cx = -TRAILER_L
    wheels = []
    for ax_i, ax in enumerate((cx + 0.27, cx - 0.27)):
        for side, wy in (("L", 0.63), ("R", -0.63)):
            n = f"tr_w{side}{ax_i}"
            wheels.append(
                f"""
          <body name="{n}" pos="{ax:.3f} {wy:.3f} -0.18">
            <joint name="{n}_j" type="hinge" axis="0 1 0" damping="0.02" armature="0.01"/>
            <geom name="{n}_g" type="cylinder" size="0.16 0.06" euler="1.5707963 0 0"
                  rgba="0.12 0.12 0.14 1" friction="0.8 0.005 0.0005" condim="3" priority="1"
                  solref="0.03 1" mass="2"/>
          </body>"""
            )
    rails = []
    for sy in (by, -by):
        rails.append(
            f'<geom type="capsule" fromto="{cx + bx:.3f} {sy:.3f} 0.06 {cx - bx:.3f} {sy:.3f} 0.06" '
            f'size="0.018" rgba="0.30 0.30 0.33 1" contype="0" conaffinity="0" mass="0.3"/>'
        )
    bands = []
    for off in (-0.45, 0.0, 0.45):
        bands.append(
            f'<geom type="cylinder" size="{TRAILER_MODULE_R + 0.012:.3f} 0.03" '
            f'pos="{cx + off:.3f} 0 {bz + TRAILER_MODULE_R:.3f}" euler="0 1.5707963 0" '
            f'rgba="0.85 0.62 0.15 1" contype="0" conaffinity="0" mass="0.2"/>'
        )
    mz = bz + TRAILER_MODULE_R
    return f"""
      <body name="trailer" pos="{HITCH_X} 0 {HITCH_Z}">
        <joint name="hitch_yaw" type="hinge" axis="0 0 1" limited="true"
               range="{-HITCH_LIMIT} {HITCH_LIMIT}" damping="2.0" armature="0.05"/>
        <joint name="hitch_pitch" type="hinge" axis="0 1 0" limited="true"
               range="{-HITCH_PITCH_LIMIT} {HITCH_PITCH_LIMIT}" damping="3.0" armature="0.05"/>
        <site name="hitch_site" pos="0 0 0" size="0.035" rgba="1 0.8 0.2 0.8"/>
        <geom name="tr_ball" type="sphere" size="0.06" rgba="0.2 0.2 0.22 1"
              contype="0" conaffinity="0" mass="0.5"/>
        <geom name="tr_tongue_L" type="capsule" fromto="0 0 0 {cx + bx:.3f} 0.42 0" size="0.03"
              rgba="0.35 0.35 0.38 1" contype="0" conaffinity="0" mass="0.8"/>
        <geom name="tr_tongue_R" type="capsule" fromto="0 0 0 {cx + bx:.3f} -0.42 0" size="0.03"
              rgba="0.35 0.35 0.38 1" contype="0" conaffinity="0" mass="0.8"/>
        <geom name="tr_bed" type="box" size="{bx} {by} {bz}" pos="{cx} 0 0"
              rgba="0.55 0.54 0.50 1" friction="0.9 0.02 0.005" mass="14"/>
        {"".join(rails)}
        <geom name="tr_saddle_f" type="box" size="0.08 0.30 0.06" pos="{cx + 0.45:.3f} 0 {bz + 0.05:.3f}"
              rgba="0.3 0.3 0.32 1" contype="0" conaffinity="0" mass="0.5"/>
        <geom name="tr_saddle_r" type="box" size="0.08 0.30 0.06" pos="{cx - 0.45:.3f} 0 {bz + 0.05:.3f}"
              rgba="0.3 0.3 0.32 1" contype="0" conaffinity="0" mass="0.5"/>
        <geom name="tr_module" type="cylinder" size="{TRAILER_MODULE_R} {TRAILER_MODULE_HL}"
              pos="{cx} 0 {mz:.3f}" euler="0 1.5707963 0" rgba="0.88 0.88 0.84 1"
              friction="0.9 0.02 0.005" mass="28"/>
        {"".join(bands)}
        <geom name="tr_hatch" type="cylinder" size="0.22 0.02" pos="{cx - TRAILER_MODULE_HL - 0.02:.3f} 0 {mz:.3f}"
              euler="0 1.5707963 0" rgba="0.25 0.45 0.75 1" contype="0" conaffinity="0" mass="0.2"/>
        <site name="trailer_center" pos="{cx} 0 0" size="0.03" rgba="1 1 1 0"/>
        <site name="trailer_rear" pos="{cx - bx - 0.05:.3f} 0 0.12" size="0.03" rgba="0.2 1 0.4 0"/>
        <site name="trailer_hatch" pos="{cx - TRAILER_HATCH_OFF:.3f} 0 {mz:.3f}" size="0.03" rgba="1 1 1 0"/>
        <geom name="tr_strobe_L" type="box" size="0.03 0.07 0.035" pos="{cx - bx - 0.01:.3f} {by - 0.06:.3f} 0.07"
              material="lamp" rgba="0.35 0.20 0.04 1" contype="0" conaffinity="0" mass="0.05"/>
        <geom name="tr_strobe_R" type="box" size="0.03 0.07 0.035" pos="{cx - bx - 0.01:.3f} {-by + 0.06:.3f} 0.07"
              material="lamp" rgba="0.35 0.20 0.04 1" contype="0" conaffinity="0" mass="0.05"/>
        <light name="tr_reverse_lamp" mode="fixed" pos="{cx - bx:.3f} 0 0.20" dir="-1 0 -0.10"
               diffuse="0.0 0.0 0.0" specular="0 0 0" cutoff="60" exponent="5" castshadow="false"/>
        {"".join(wheels)}
      </body>"""


def _rover_body_only(
    index: int,
    x: float,
    y: float,
    yaw: float,
    rgba: Tuple[float, float, float],
    z0: float = 1.45,
    variant: str = "std",
) -> str:
    """Procedural MoonBot-inspired six-wheel chassis (+ arm | trailer | flatbed)."""
    r, g, b = rgba
    prefix = f"r{index}"
    wheel_xs = (-0.55, 0.0, 0.55)
    track = HALF_TRACK
    wheel_r, wheel_w = WHEEL_R, 0.07

    wheels = []
    # "L" wheels on the +Y (left) side so (right - left) > 0 yaws CCW (+wz).
    for y_off, side_name in ((track, "L"), (-track, "R")):
        for wi, wx in enumerate(wheel_xs):
            wname = f"{prefix}_w{side_name}{wi}"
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

    arm_col = "" if variant == "std" else ' contype="0" conaffinity="0"'
    if variant == "carrier":
        bx, by, bz = CARRIER_BED
        top = f"""
      <geom name="{prefix}_bed" type="box" size="{bx} {by} {bz}" pos="0 0 {CARRIER_BED_Z}"
            rgba="0.50 0.50 0.47 1" friction="1.2 0.05 0.01" mass="6"/>
      <geom type="capsule" fromto="{bx} {by} {CARRIER_BED_Z + 0.05}  {-bx} {by} {CARRIER_BED_Z + 0.05}"
            size="0.02" rgba="{r} {g} {b} 1" contype="0" conaffinity="0" mass="0.3"/>
      <geom type="capsule" fromto="{bx} {-by} {CARRIER_BED_Z + 0.05}  {-bx} {-by} {CARRIER_BED_Z + 0.05}"
            size="0.02" rgba="{r} {g} {b} 1" contype="0" conaffinity="0" mass="0.3"/>
      <geom type="box" size="0.10 0.30 0.10" pos="0.62 0 {CARRIER_BED_Z + 0.13}"
            rgba="{r} {g} {b} 1" contype="0" conaffinity="0" mass="1"/>
      {{chocks}}
      <site name="{prefix}_bed_site" pos="0 0 {CARRIER_BED_Z + bz}" size="0.03" rgba="1 1 1 0"/>"""
        top = top.replace("{chocks}", "".join(
            f'<geom name="{prefix}_chock_{k}" type="box" size="0.07 0.07 0.04" '
            f'pos="{sx * 0.86:.3f} {sy * 0.56:.3f} {CARRIER_BED_Z + bz + 0.04:.3f}" '
            f'rgba="0.85 0.62 0.12 1" friction="1.2 0.05 0.01" mass="0.3"/>'
            for k, (sx, sy) in enumerate(((1, 1), (1, -1), (-1, 1), (-1, -1)))
        ))
    else:
        top = f"""
      <geom name="{prefix}_deck" type="box" size="0.55 0.32 0.04" pos="0 0 0.16"
            rgba="{r*0.85:.2f} {g*0.85:.2f} {b*0.85:.2f} 1" mass="4"/>
      <body name="{prefix}_arm_base" pos="-0.15 0 0.22">
        <joint name="{prefix}_arm_yaw" type="hinge" axis="0 0 1" range="-2.5 2.5" damping="0.5"/>
        <geom type="cylinder" size="0.08 0.05" rgba="0.7 0.7 0.75 1" mass="1.5"{arm_col}/>
        <body name="{prefix}_arm_link1" pos="0 0 0.08">
          <joint name="{prefix}_arm_shoulder" type="hinge" axis="0 1 0" range="-1.4 1.4" damping="0.8"/>
          <geom type="capsule" fromto="0 0 0  0.45 0 0" size="0.045" rgba="0.85 0.55 0.2 1" mass="2"{arm_col}/>
          <body name="{prefix}_arm_link2" pos="0.45 0 0">
            <joint name="{prefix}_arm_elbow" type="hinge" axis="0 1 0" range="-2.0 2.0" damping="0.6"/>
            <geom type="capsule" fromto="0 0 0  0.35 0 0" size="0.035" rgba="0.9 0.6 0.25 1" mass="1.2"{arm_col}/>
            <geom type="box" size="0.04 0.06 0.03" pos="0.38 0 0" rgba="0.3 0.3 0.35 1" mass="0.4"{arm_col}/>
          </body>
        </body>
      </body>"""

    trailer = _trailer_xml() if variant == "tractor" else ""

    return f"""
    <body name="{prefix}_chassis" pos="{x:.3f} {y:.3f} {z0:.3f}" euler="0 0 {yaw:.3f}">
      <freejoint name="{prefix}_free"/>
      <geom name="{prefix}_body" type="box" size="0.70 0.40 0.14"
            rgba="{r} {g} {b} 1" friction="0.8 0.05 0.01" mass="28"/>
      <geom name="{prefix}_rocker_L" type="capsule" fromto="-0.55 -0.42 -0.05  0.55 -0.42 -0.05"
            size="0.04" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0" mass="1"/>
      <geom name="{prefix}_rocker_R" type="capsule" fromto="-0.55  0.42 -0.05  0.55  0.42 -0.05"
            size="0.04" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0" mass="1"/>
      <site name="{prefix}_imu" pos="0 0 0" size="0.02" rgba="1 1 1 0"/>
      <site name="{prefix}_lidar" pos="0.72 0 0.10" size="0.03" rgba="0.2 1 0.4 0.8"/>
      <site name="{prefix}_cam" pos="0.70 0 0.22" size="0.025" rgba="0.9 0.9 1 0.6"
            zaxis="1 0 0"/>
      <light name="{prefix}_head" mode="fixed" pos="0.74 0 0.16"
             dir="1 0 -0.10" diffuse="0.80 0.78 0.70" specular="0.1 0.1 0.1"
             cutoff="50" exponent="8" castshadow="false"/>
      <geom type="box" size="0.012 0.05 0.02" pos="0.705 0.16 0.12" material="lamp"
            rgba="0.95 0.95 0.85 1" contype="0" conaffinity="0" mass="0.01"/>
      <geom type="box" size="0.012 0.05 0.02" pos="0.705 -0.16 0.12" material="lamp"
            rgba="0.95 0.95 0.85 1" contype="0" conaffinity="0" mass="0.01"/>
      {top}
      {"".join(wheels)}
      {trailer}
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
                f'ctrlrange="-25 25" forcelimited="true" forcerange="-46 46"/>'
            )
    return "\n    ".join(acts)


def _rover_sensors_only(index: int) -> str:
    p = f"r{index}"
    return (
        f'<accelerometer name="{p}_acc" site="{p}_imu"/>'
        f'<gyro name="{p}_gyro" site="{p}_imu"/>'
    )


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


ROVER_COLORS = [(0.20, 0.55, 0.85), (0.85, 0.35, 0.25), (0.30, 0.75, 0.45)]


def _scene_header(model_name: str) -> str:
    """Shared <option>/<visual>/<asset> block (lunar gravity + south-pole look)."""
    return f"""
<mujoco model="{model_name}">
  <compiler angle="radian" coordinate="local" inertiafromgeom="true"/>
  <option timestep="{PHYS_DT}" gravity="{LUNAR_GRAVITY[0]} {LUNAR_GRAVITY[1]} {LUNAR_GRAVITY[2]}"
          cone="elliptic" impratio="5" viscosity="0" density="0" integrator="implicitfast"/>
  <statistic extent="40" center="0 0 1"/>

  <visual>
    <!-- Headlight = cool earthshine / regolith bounce ambient: shadowed craters
         stay dramatic but readable under the 5 deg raking sun. -->
    <headlight diffuse="0.10 0.11 0.14" ambient="0.10 0.11 0.135" specular="0.0 0.0 0.0"/>
    <rgba haze="0 0 0 1"/>
    <global azimuth="110" elevation="-55" offwidth="2400" offheight="1440"/>
    <!-- znear/zfar are relative to statistic extent (40 m): 0.12 m near clip
         keeps the Pilot Cam from clipping nearby trailer / payload geometry. -->
    <map shadowclip="1.6" shadowscale="0.6" znear="0.003" zfar="25"/>
    <quality shadowsize="8192"/>
  </visual>

  <default>
    <geom contype="1" conaffinity="1" friction="1.3 0.05 0.01" solref="0.02 1" solimp="0.9 0.95 0.001"
          material="matte"/>
    <joint damping="0.05" armature="0.01"/>
  </default>

  <asset>
    <hfield name="lunar_hfield" nrow="{HFIELD_NROW}" ncol="{HFIELD_NCOL}"
            size="{TERRAIN_HALF_X} {TERRAIN_HALF_Y} {HFIELD_PEAK} 0.15"/>
    <texture type="skybox" builtin="gradient" rgb1="0 0 0" rgb2="0 0 0" width="512" height="512"/>
    <!-- Placeholder buffer: overwritten at startup by generate_regolith_texture()
         (pure-NumPy procedural albedo, uploaded via model.tex_data). -->
    <texture name="regolith" type="2d" builtin="flat" rgb1="0.34 0.33 0.31"
             width="{REGOLITH_TEX_RES}" height="{REGOLITH_TEX_RES}"/>
    <material name="regolith_mat" texture="regolith" texrepeat="1 1" reflectance="0.01"
              specular="0.02" shininess="0.02"/>
    <material name="matte" rgba="0.5 0.5 0.5 1" specular="0.12" shininess="0.15"/>
    <material name="basalt" rgba="0.27 0.27 0.26 1" specular="0.02" shininess="0.02" reflectance="0"/>
    <material name="metal" rgba="0.6 0.6 0.62 1" specular="0.35" shininess="0.45"/>
    <material name="hab_shell" rgba="0.72 0.72 0.69 1" specular="0.06" shininess="0.15"/>
    <material name="solar" rgba="0.08 0.12 0.30 1" specular="0.55" shininess="0.8" reflectance="0.05"/>
    <material name="lamp" rgba="1 0.8 0.3 1" emission="1.0" specular="0"/>
    <material name="bay_paint" rgba="0.95 0.78 0.12 1" emission="0.35" specular="0"/>
    <material name="pad_mat" rgba="0.46 0.45 0.42 1" reflectance="0.0" specular="0.02"/>
  </asset>
"""


SUN_ELEV_DEG = 5.0     # Artemis south-pole raking sun (long shadows)
SUN_TRAVEL_AZ_DEG = 160.0  # light travels toward -x (sun low in the east-southeast)


def _sun_xml() -> str:
    el = math.radians(SUN_ELEV_DEG)
    az = math.radians(SUN_TRAVEL_AZ_DEG)
    sun_dir = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), -math.sin(el))
    sun_dist = 120.0
    sun_pos = tuple(-d * sun_dist for d in sun_dir)
    # Earthshine: faint cool fill from high in the opposite sky (no shadows).
    e_dir = (-0.35 * sun_dir[0], -0.35 * sun_dir[1], -0.94)
    return f"""
    <light name="sun" directional="true" pos="{sun_pos[0]:.2f} {sun_pos[1]:.2f} {sun_pos[2]:.2f}"
           dir="{sun_dir[0]:.4f} {sun_dir[1]:.4f} {sun_dir[2]:.4f}"
           diffuse="1.12 1.08 0.98" specular="0.20 0.19 0.18" castshadow="true"/>
    <light name="earthshine" directional="true" pos="0 0 60"
           dir="{e_dir[0]:.4f} {e_dir[1]:.4f} {e_dir[2]:.4f}"
           diffuse="0.10 0.12 0.17" specular="0 0 0" castshadow="false"/>
    <geom name="terrain" type="hfield" hfield="lunar_hfield" material="regolith_mat"
          friction="1.6 0.08 0.02" condim="3"/>"""


def build_wander_world(rng: np.random.Generator) -> ScenarioWorld:
    """Original 3-rover 100 m x 100 m south-pole arena (RNG order preserved)."""
    spawns = [(-3.0, -2.0, 0.5), (3.0, 2.0, -0.4), (0.0, 4.5, 1.1)]
    bodies, acts, sens = [], [], []
    for i in range(N_ROVERS_DEFAULT):
        x, y, yaw = spawns[i]
        bodies.append(_rover_body_only(i, x, y, yaw, ROVER_COLORS[i]))
        acts.append(_rover_actuators_only(i))
        sens.append(_rover_sensors_only(i))
    rocks = _rock_geoms_xml(rng)
    xml = (
        _scene_header("visor_lunar_south_pole")
        + f"""
  <worldbody>
    {_sun_xml()}
    <geom name="landing_pad" type="cylinder" size="{PAD_HALF} 0.04"
          pos="{PAD_CENTER[0]} {PAD_CENTER[1]} 0.9"
          rgba="0.55 0.52 0.45 0.55" contype="0" conaffinity="0"/>
    {rocks}
    {"".join(bodies)}
  </worldbody>
  <actuator>
    {"".join(acts)}
  </actuator>
  <sensor>
    {"".join(sens)}
  </sensor>
</mujoco>
"""
    )
    cam = CameraState(np.array([0.0, 0.0, 0.5]), 55.0, 110.0, -58.0)
    return ScenarioWorld("wander", xml, None, N_ROVERS_DEFAULT, cam, rover_spawns=spawns)


# Scenario A layout (world meters)
TA_BASE = 0.90
TA_PAD_C = (-6.2, 0.0)
TA_PAD_HALF = 3.7
TA_SPAWN = (-0.2, 1.10, 0.0)       # rover start: laterally offset -> reverse S-curve
TA_DOCK_FACE_X = -9.55             # habitat airlock collar face (docking gate plane)
TA_DOCK_Y = 0.0                    # docking axis (y)
TA_DOCK_Z = 0.775                  # module axis height above the pad (settled trailer)
TA_DOCK_TRAILER_X = TA_DOCK_FACE_X + 0.06 + TRAILER_HATCH_OFF  # docked trailer center
TA_HUB_C = (-11.65, 0.0)
TA_HUB_R = 1.25
TA_BAY_C = (TA_DOCK_TRAILER_X + 0.05, 0.0)
TA_BAY_HALF = (1.15, 0.95)


def _habitat_xml(zp: float) -> str:
    """Deployed multi-module surface habitat with an airlock docking port (+x face)."""
    hx, hy = TA_HUB_C
    R = TA_HUB_R
    hub_z = zp + 1.45
    dz = zp + TA_DOCK_Z
    face = TA_DOCK_FACE_X
    tun_x0 = hx + math.sqrt(max(R * R - (hub_z - dz) ** 2, 0.0)) - 0.15
    tun_hl = 0.5 * (face - 0.07 - tun_x0)
    tun_cx = tun_x0 + tun_hl
    parts = [
        # Pressurized main hub: horizontal cylinder (axis y) on cradle saddles.
        f'<geom name="hab_hub" type="cylinder" size="{R} 2.1" pos="{hx} {hy} {hub_z:.3f}" '
        f'euler="1.5707963 0 0" material="hab_shell"/>',
        f'<geom type="sphere" size="{R * 0.98:.3f}" pos="{hx} {hy + 2.1:.3f} {hub_z:.3f}" material="hab_shell" '
        f'contype="0" conaffinity="0"/>',
        f'<geom type="sphere" size="{R * 0.98:.3f}" pos="{hx} {hy - 2.1:.3f} {hub_z:.3f}" material="hab_shell" '
        f'contype="0" conaffinity="0"/>',
    ]
    for oy in (-1.5, -0.5, 0.5, 1.5):  # MLI bands
        parts.append(
            f'<geom type="cylinder" size="{R + 0.015:.3f} 0.05" pos="{hx} {hy + oy:.3f} {hub_z:.3f}" '
            f'euler="1.5707963 0 0" rgba="0.80 0.62 0.20 1" contype="0" conaffinity="0"/>'
        )
    for oy in (-1.4, 1.4):  # cradle saddles
        parts.append(
            f'<geom type="box" size="0.95 0.18 0.25" pos="{hx} {hy + oy:.3f} {zp + 0.25:.3f}" '
            f'material="metal" rgba="0.42 0.42 0.45 1"/>'
        )
    # Airlock tunnel + docking collar facing the pad (+x).
    parts += [
        f'<geom name="hab_tunnel" type="cylinder" size="0.50 {tun_hl:.3f}" pos="{tun_cx:.3f} {TA_DOCK_Y} {dz:.3f}" '
        f'euler="0 1.5707963 0" material="hab_shell" rgba="0.78 0.78 0.75 1" contype="0" conaffinity="0"/>',
        f'<geom name="hab_collar" type="cylinder" size="0.60 0.035" pos="{face - 0.035:.3f} {TA_DOCK_Y} {dz:.3f}" '
        f'euler="0 1.5707963 0" material="metal" rgba="0.30 0.30 0.33 1" contype="0" conaffinity="0"/>',
        f'<geom type="cylinder" size="0.40 0.02" pos="{face - 0.05:.3f} {TA_DOCK_Y} {dz:.3f}" '
        f'euler="0 1.5707963 0" rgba="0.18 0.30 0.50 1" contype="0" conaffinity="0"/>',
        f'<geom type="box" size="0.04 0.34 0.05" pos="{face - 0.25:.3f} {TA_DOCK_Y} {dz + 0.58:.3f}" '
        f'material="metal" rgba="0.35 0.35 0.38 1" contype="0" conaffinity="0"/>',
    ]
    # Docking alignment beacon lights (animated in the renderer).
    for k, ang in enumerate((45, 135, 225, 315)):
        a = math.radians(ang)
        parts.append(
            f'<geom name="hab_beacon_{k}" type="sphere" size="0.045" '
            f'pos="{face + 0.005:.3f} {TA_DOCK_Y + 0.64 * math.cos(a):.3f} {dz + 0.64 * math.sin(a):.3f}" '
            f'material="lamp" rgba="0.30 0.22 0.05 1" contype="0" conaffinity="0"/>'
        )
    # Guide rails / cradle the trailer backs between (visual, wheels pass outside).
    for sy in (0.98, -0.98):
        parts.append(
            f'<geom type="box" size="1.40 0.035 0.05" pos="{face + 1.40:.3f} {TA_DOCK_Y + sy:.3f} {zp + 0.05:.3f}" '
            f'material="metal" rgba="0.55 0.55 0.58 1" contype="0" conaffinity="0"/>'
        )
        parts.append(
            f'<geom type="box" size="0.06 0.06 0.20" pos="{face + 0.06:.3f} {TA_DOCK_Y + sy:.3f} {zp + 0.20:.3f}" '
            f'rgba="0.85 0.62 0.12 1" contype="0" conaffinity="0"/>'
        )
    # Second (vertical) pressurized module + connecting node.
    parts += [
        f'<geom type="cylinder" size="1.0 1.25" pos="{hx - 0.4:.3f} {hy + 3.7:.3f} {zp + 1.25:.3f}" material="hab_shell"/>',
        f'<geom type="cylinder" size="1.02 0.05" pos="{hx - 0.4:.3f} {hy + 3.7:.3f} {zp + 1.9:.3f}" '
        f'rgba="0.80 0.62 0.20 1" contype="0" conaffinity="0"/>',
        f'<geom type="sphere" size="0.9" pos="{hx - 0.4:.3f} {hy + 3.7:.3f} {zp + 2.4:.3f}" material="hab_shell" '
        f'contype="0" conaffinity="0"/>',
        # Inflatable dome / logistics module on the south side.
        f'<geom type="ellipsoid" size="1.3 1.3 0.95" pos="{hx - 0.6:.3f} {hy - 3.9:.3f} {zp:.3f}" material="hab_shell" '
        f'rgba="0.80 0.79 0.74 1"/>',
    ]
    # Vertical solar arrays on masts (south-pole sun is at the horizon).
    sun_n = (-math.cos(math.radians(SUN_TRAVEL_AZ_DEG)), -math.sin(math.radians(SUN_TRAVEL_AZ_DEG)))
    pyaw = math.atan2(sun_n[1], sun_n[0])
    for k, (ax, ay) in enumerate(((hx - 2.6, hy + 1.6), (hx - 2.6, hy - 1.6), (hx - 3.2, hy + 5.6))):
        parts.append(
            f'<geom type="cylinder" size="0.07 2.2" pos="{ax:.3f} {ay:.3f} {zp + 2.2:.3f}" material="metal" '
            f'rgba="0.55 0.55 0.58 1"/>'
        )
        parts.append(
            f'<geom type="box" size="0.03 0.80 0.55" pos="{ax + 0.12 * math.cos(pyaw):.3f} '
            f'{ay + 0.12 * math.sin(pyaw):.3f} {zp + 3.55:.3f}" euler="0 0 {pyaw:.3f}" material="solar" '
            f'contype="0" conaffinity="0"/>'
        )
    # Soft localized work-lights on the docking bay.
    lights = (
        f'<light name="bay_light" mode="fixed" pos="{face - 0.2:.3f} {TA_DOCK_Y + 1.6:.3f} {zp + 3.0:.3f}" '
        f'dir="0.75 -0.35 -0.75" diffuse="0.55 0.53 0.48" specular="0.05 0.05 0.05" cutoff="38" exponent="10" '
        f'castshadow="false"/>'
        f'<light name="port_light" mode="fixed" pos="{face - 0.1:.3f} {TA_DOCK_Y} {zp + 1.55:.3f}" '
        f'dir="1 0 -0.45" diffuse="0.40 0.42 0.45" specular="0 0 0" cutoff="30" exponent="12" '
        f'castshadow="false"/>'
    )
    return "\n    ".join(parts) + lights


def build_trailer_world(rng: np.random.Generator) -> ScenarioWorld:
    """Scenario A - carrier trailer backing a habitat module into a docking port."""
    px, py = TA_PAD_C
    hp = TA_PAD_HALF
    off = hp + 0.55
    berms = [
        (px - off + 0.4, py + off, px + hp - 0.6, py + off),   # north
        (px - off + 0.4, py - off, px + hp - 0.6, py - off),   # south
    ]
    flat = [
        (px, py, hp + 0.3, hp + 0.3, 3.0),               # pad
        (2.0, 0.0, 6.5, 2.6, 4.0),                       # approach apron (open east)
        (TA_HUB_C[0] - 1.0, 0.0, 3.0, 5.5, 2.5),         # habitat site
    ]
    elevation = generate_worksite_heightfield(HFIELD_NROW, HFIELD_NCOL, rng, flat, berms, TA_BASE)
    rocks = _worksite_rocks_xml(rng, [(-3.5, 0.0, 11.5, 6.5)])

    zp = TA_BASE
    bcx, bcy = TA_BAY_C
    bhx, bhy = TA_BAY_HALF
    lw = 0.045
    strips = [
        (bcx, bcy + bhy, bhx + lw, lw),
        (bcx, bcy - bhy, bhx + lw, lw),
    ]
    strip_xml = "".join(
        f'<geom type="box" size="{sx:.3f} {sy:.3f} 0.004" pos="{cx:.3f} {cy:.3f} {zp + 0.016:.3f}" '
        f'material="bay_paint" contype="0" conaffinity="0"/>'
        for cx, cy, sx, sy in strips
    )
    # Approach chevrons pointing into the bay
    for k in range(3):
        cx = bcx + bhx + 0.9 + 0.8 * k
        for sgn in (1, -1):
            strip_xml += (
                f'<geom type="box" size="0.30 0.03 0.004" pos="{cx:.3f} {sgn * 0.22:.3f} {zp + 0.016:.3f}" '
                f'euler="0 0 {sgn * 0.6:.3f}" material="bay_paint" contype="0" conaffinity="0"/>'
            )

    x, y, yaw = TA_SPAWN
    rover = _rover_body_only(0, x, y, yaw, ROVER_COLORS[0], z0=zp + 0.40, variant="tractor")
    xml = (
        _scene_header("visor_scenario_a_trailer")
        + f"""
  <worldbody>
    {_sun_xml()}
    <geom name="landing_pad" type="box" size="{hp} {hp} 0.006" pos="{px} {py} {zp + 0.006:.3f}"
          material="pad_mat" contype="0" conaffinity="0"/>
    {strip_xml}
    {_habitat_xml(zp)}
    {rocks}
    {rover}
  </worldbody>
  <actuator>
    {_rover_actuators_only(0)}
  </actuator>
  <sensor>
    {_rover_sensors_only(0)}
  </sensor>
</mujoco>
"""
    )
    cam = CameraState(np.array([-5.6, 0.2, zp + 0.6]), 13.5, 200.0, -30.0)
    return ScenarioWorld(
        "trailer", xml, elevation, 1, cam, berms=berms, rover_spawns=[TA_SPAWN], pad_level=zp
    )


# Scenario B layout
TB_BASE = 0.90


def crane_tip_offset(yaw: float, pitch: float) -> np.ndarray:
    """Boom-tip position relative to the lander base (analytic FK)."""
    c, s = math.cos(pitch), math.sin(pitch)
    local = np.array([BOOM_LEN * c + BOOM_TIP_DROP * s, 0.0, BOOM_LEN * s - BOOM_TIP_DROP * c])
    return np.array([0.0, 0.0, CRANE_TURRET_Z + CRANE_BOOM_Z]) + rot_z(yaw) @ local


def _crane_xml(gz: float) -> str:
    lx, ly = LANDER_XY
    legs = []
    for sx in (1, -1):
        for sy in (1, -1):
            legs.append(
                f'<geom type="capsule" fromto="{0.85*sx} {0.85*sy} 1.15  {1.55*sx} {1.55*sy} 0.10" '
                f'size="0.06" rgba="0.70 0.68 0.62 1"/>'
                f'<geom type="cylinder" size="0.24 0.03" pos="{1.55*sx} {1.55*sy} 0.04" '
                f'rgba="0.60 0.58 0.52 1"/>'
            )
    bl = BOOM_LEN
    chords = []
    for yy in (0.14, -0.14):
        for zz in (0.12, -0.12):
            chords.append(
                f'<geom type="capsule" fromto="0 {yy} {zz}  {bl} {yy * 0.35:.3f} {zz * 0.35:.3f}" '
                f'size="0.025" rgba="0.92 0.55 0.12 1" contype="0" conaffinity="0" mass="6"/>'
            )
    lacing = []
    n_lace = 10
    for side in (1, -1):
        for k in range(n_lace):
            x0 = bl * k / n_lace
            x1 = bl * (k + 1) / n_lace
            f0 = 1.0 - 0.65 * k / n_lace
            f1 = 1.0 - 0.65 * (k + 1) / n_lace
            z0, z1 = (0.12 * f0, -0.12 * f1) if k % 2 == 0 else (-0.12 * f0, 0.12 * f1)
            lacing.append(
                f'<geom type="capsule" fromto="{x0:.3f} {side * 0.14 * f0:.3f} {z0:.3f}  '
                f'{x1:.3f} {side * 0.14 * f1:.3f} {z1:.3f}" size="0.011" '
                f'rgba="0.95 0.65 0.20 1" contype="0" conaffinity="0" mass="0.25"/>'
            )
    return f"""
    <body name="lander" pos="{lx} {ly} {gz:.3f}">
      <geom name="lander_deck" type="box" size="1.10 1.10 0.12" pos="0 0 1.25" rgba="0.80 0.76 0.58 1"/>
      <geom type="cylinder" size="0.55 0.35" pos="0 0 0.78" rgba="0.55 0.55 0.58 1" contype="0" conaffinity="0"/>
      <geom type="cylinder" size="0.35 0.18" pos="0 0 0.28" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0"/>
      <geom type="box" size="0.9 0.05 0.25" pos="0 1.12 1.0" rgba="0.75 0.70 0.45 1" contype="0" conaffinity="0"/>
      {"".join(legs)}
      <geom name="crane_pedestal" type="cylinder" size="0.22 0.45" pos="0 0 1.82" rgba="0.35 0.35 0.40 1"/>
      <body name="crane_turret" pos="0 0 {CRANE_TURRET_Z}">
        <joint name="boom_yaw" type="hinge" axis="0 0 1" limited="true"
               range="{BOOM_YAW_RANGE[0]} {BOOM_YAW_RANGE[1]}" damping="3300" armature="40"/>
        <geom type="box" size="0.32 0.28 0.14" pos="-0.05 0 0.14" rgba="0.88 0.55 0.15 1"
              contype="0" conaffinity="0" mass="60"/>
        <body name="crane_boom" pos="0 0 {CRANE_BOOM_Z}">
          <joint name="boom_pitch" type="hinge" axis="0 -1 0" limited="true"
                 range="{BOOM_PITCH_RANGE[0] - 0.05} {BOOM_PITCH_RANGE[1] + 0.05}" damping="5000" armature="60"/>
          <site name="boom_pivot" pos="0 0 0" size="0.04" rgba="1 1 1 0"/>
          {"".join(chords)}
          {"".join(lacing)}
          <geom type="box" size="0.26 0.22 0.18" pos="-0.55 0 0" rgba="0.35 0.35 0.38 1"
                contype="0" conaffinity="0" mass="50"/>
          <geom type="cylinder" size="0.13 0.05" pos="{bl} 0 {-BOOM_TIP_DROP * 0.5:.3f}" euler="1.5707963 0 0"
                material="metal" rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0" mass="1"/>
          <geom type="box" size="0.10 0.07 0.10" pos="{bl - 0.05:.3f} 0 0.02" rgba="0.92 0.55 0.12 1"
                contype="0" conaffinity="0" mass="1"/>
          <geom type="box" size="0.03 0.05 0.03" pos="{bl - 0.08:.3f} 0 -0.14" material="lamp"
                rgba="1 0.95 0.85 1" contype="0" conaffinity="0" mass="0.05"/>
          <site name="boom_tip" pos="{bl} 0 {-BOOM_TIP_DROP}" size="0.04" rgba="1 0.9 0.3 0"/>
          <light name="tip_light" mode="targetbody" target="payload" pos="{bl - 0.08:.3f} 0 -0.18"
                 diffuse="0.55 0.54 0.50" specular="0.05 0.05 0.05" cutoff="28" exponent="10"
                 castshadow="false"/>
        </body>
      </body>
    </body>"""


def _payload_xml(pos: Sequence[float]) -> str:
    """Habitat module + separate hook block / spreader / sling rig (weld-latched)."""
    hh = PAYLOAD_HH
    px, py, pz = pos
    lug_z = PAYLOAD_TOP - HOOK_ABOVE_COM     # sling lugs, in hook frame
    bar_z = lug_z + 0.40                     # spreader frame
    lugs = "".join(
        f'<geom type="box" size="0.035 0.035 0.03" pos="{sx * 0.22:.3f} {sy * 0.22:.3f} {hh + 0.02:.3f}" '
        f'material="metal" rgba="0.35 0.35 0.38 1" contype="0" conaffinity="0" mass="0.1"/>'
        for sx in (1, -1) for sy in (1, -1)
    )
    rig = []
    corners = [(sx * 0.30, sy * 0.30) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))]
    for k in range(4):
        (x0, y0), (x1, y1) = corners[k], corners[(k + 1) % 4]
        rig.append(f'<geom type="capsule" fromto="{x0} {y0} {bar_z:.3f} {x1} {y1} {bar_z:.3f}" size="0.022" '
                   f'material="metal" rgba="0.90 0.58 0.12 1" contype="0" conaffinity="0" mass="0.35"/>')
    for (x0, y0) in corners:
        rig.append(f'<geom type="capsule" fromto="{x0} {y0} {bar_z:.3f} 0 0 -0.20" size="0.006" '
                   f'rgba="0.15 0.15 0.16 1" contype="0" conaffinity="0" mass="0.05"/>')
        rig.append(f'<geom type="capsule" fromto="{x0} {y0} {bar_z:.3f} {x0 * 0.73:.3f} {y0 * 0.73:.3f} '
                   f'{lug_z + 0.03:.3f}" size="0.006" rgba="0.15 0.15 0.16 1" contype="0" conaffinity="0" '
                   f'mass="0.05"/>')
    return f"""
    <body name="payload" pos="{px:.4f} {py:.4f} {pz:.4f}">
      <joint name="payload_free" type="free" damping="0.01"/>
      <geom name="payload_body" type="cylinder" size="{PAYLOAD_R} {hh}" material="hab_shell"
            mass="{PAYLOAD_MASS}" friction="0.9 0.02 0.005" solref="0.02 1.6" solimp="0.95 0.99 0.002"/>
      <geom type="cylinder" size="{PAYLOAD_R + 0.012:.3f} 0.03" pos="0 0 {hh * 0.55:.3f}"
            rgba="0.85 0.62 0.15 1" contype="0" conaffinity="0" mass="0.2"/>
      <geom type="cylinder" size="{PAYLOAD_R + 0.012:.3f} 0.03" pos="0 0 {-hh * 0.55:.3f}"
            rgba="0.85 0.62 0.15 1" contype="0" conaffinity="0" mass="0.2"/>
      <geom type="box" size="0.02 0.14 0.20" pos="{PAYLOAD_R:.3f} 0 0" rgba="0.25 0.45 0.75 1"
            contype="0" conaffinity="0" mass="0.2"/>
      <geom type="cylinder" size="0.12 0.025" pos="0 0 {hh + 0.02:.3f}" rgba="0.3 0.3 0.32 1"
            contype="0" conaffinity="0" mass="0.2"/>
      {lugs}
      <site name="payload_top" pos="0 0 {PAYLOAD_TOP}" size="0.03" rgba="1 0.9 0.3 0"/>
    </body>
    <body name="hook" pos="{px:.4f} {py:.4f} {pz + HOOK_ABOVE_COM:.4f}">
      <joint name="hook_free" type="free" damping="0.002"/>
      <site name="hook_eye" pos="0 0 0" size="0.02" rgba="1 1 1 0"/>
      <geom type="box" size="0.07 0.10 0.09" pos="0 0 -0.11" material="metal" rgba="0.95 0.70 0.10 1"
            contype="0" conaffinity="0" mass="0.8"/>
      <geom type="cylinder" size="0.075 0.02" pos="0 0.105 -0.08" euler="1.5707963 0 0" material="metal"
            rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0" mass="0.1"/>
      <geom type="cylinder" size="0.075 0.02" pos="0 -0.105 -0.08" euler="1.5707963 0 0" material="metal"
            rgba="0.25 0.25 0.28 1" contype="0" conaffinity="0" mass="0.1"/>
      <geom type="capsule" fromto="0 0 -0.20 0 0 -0.26" size="0.018" material="metal" rgba="0.3 0.3 0.32 1"
            contype="0" conaffinity="0" mass="0.15"/>
      {"".join(rig)}
    </body>"""


def staging_xy() -> Tuple[float, float]:
    """World xy of the payload staging pad (under the boom tip at BOOM_YAW0)."""
    t = crane_tip_offset(BOOM_YAW0, BOOM_PITCH0)
    return LANDER_XY[0] + float(t[0]), LANDER_XY[1] + float(t[1])


def _staging_xml(gz: float) -> str:
    sx, sy = staging_xy()
    h = STAGE_H
    legs = "".join(
        f'<geom type="box" size="0.05 0.05 {h * 0.5:.3f}" pos="{sx + ox * 0.52:.3f} {sy + oy * 0.52:.3f} '
        f'{gz + h * 0.5:.3f}" material="metal" rgba="0.45 0.45 0.48 1" contype="0" conaffinity="0"/>'
        for ox in (1, -1) for oy in (1, -1)
    )
    marks = "".join(
        f'<geom type="box" size="{STAGE_HALF:.3f} 0.025 0.003" pos="{sx:.3f} {sy + s * (STAGE_HALF - 0.03):.3f} '
        f'{gz + h + 0.003:.3f}" material="bay_paint" contype="0" conaffinity="0"/>'
        for s in (1, -1)
    )
    return f"""
    <geom name="stage_deck" type="box" size="{STAGE_HALF} {STAGE_HALF} 0.04" pos="{sx:.3f} {sy:.3f} {gz + h - 0.04:.3f}"
          material="metal" rgba="0.62 0.60 0.54 1" friction="1.0 0.03 0.005"/>
    {legs}{marks}
    <geom type="cylinder" size="0.95 0.006" pos="{sx:.3f} {sy:.3f} {gz + 0.006:.3f}" material="pad_mat"
          rgba="0.40 0.39 0.36 1" contype="0" conaffinity="0"/>"""


def build_crane_world(rng: np.random.Generator) -> ScenarioWorld:
    """Scenario B - lander crane offloading a habitat module onto a carrier."""
    lx, ly = LANDER_XY
    flat = [(0.0, 0.0, 7.0, 5.0, 4.0)]
    elevation = generate_worksite_heightfield(HFIELD_NROW, HFIELD_NCOL, rng, flat, [], TB_BASE)
    rocks = _worksite_rocks_xml(rng, [(0.0, 0.0, 7.0, 5.0)])
    reach = crane_tip_offset(0.0, BOOM_PITCH0)
    cx, cy = lx + reach[0], ly + reach[1]
    carrier_yaw = math.pi / 2
    carrier = _rover_body_only(
        0, cx, cy, carrier_yaw, (0.30, 0.75, 0.45), z0=TB_BASE + 0.40, variant="carrier"
    )
    sx, sy = staging_xy()
    payload_pos = (sx, sy, TB_BASE + STAGE_H + PAYLOAD_HH + 0.002)
    xml = (
        _scene_header("visor_scenario_b_crane")
        + f"""
  <worldbody>
    {_sun_xml()}
    <geom name="landing_pad" type="cylinder" size="2.4 0.006" pos="{lx} {ly} {TB_BASE + 0.006:.3f}"
          material="pad_mat" contype="0" conaffinity="0"/>
    {rocks}
    {_crane_xml(TB_BASE)}
    {_staging_xml(TB_BASE)}
    {_payload_xml(payload_pos)}
    {carrier}
  </worldbody>
  <equality>
    <!-- Hook latch: welds the hook / spreader rig to the module (E releases). -->
    <weld name="hook_latch" body1="hook" body2="payload" solref="0.01 1"/>
  </equality>
  <tendon>
    <!-- Winch cable: pull-only position servo on the spatial tendon length
         (rope cannot push: forcerange <= 0). Rendered as a sagging rope by
         VisorRenderer (tendon itself is hidden). -->
    <spatial name="hoist_cable" width="0.012" rgba="0.75 0.75 0.78 0">
      <site site="boom_tip"/>
      <site site="hook_eye"/>
    </spatial>
  </tendon>
  <actuator>
    {_rover_actuators_only(0)}
    <position name="act_boom_yaw" joint="boom_yaw" kp="15000" ctrlrange="{BOOM_YAW_RANGE[0]} {BOOM_YAW_RANGE[1]}"/>
    <position name="act_boom_pitch" joint="boom_pitch" kp="25000" ctrlrange="{BOOM_PITCH_RANGE[0]} {BOOM_PITCH_RANGE[1]}"/>
    <position name="act_hoist" tendon="hoist_cable" kp="{HOIST_KP}" kv="{HOIST_KV}" ctrlrange="0.3 6"
              forcelimited="true" forcerange="-2000 0"/>
  </actuator>
  <sensor>
    {_rover_sensors_only(0)}
  </sensor>
</mujoco>
"""
    )
    cam = CameraState(np.array([0.5, -1.0, TB_BASE + 1.5]), 12.5, 62.0, -21.0)
    return ScenarioWorld(
        "crane", xml, elevation, 1, cam, rover_spawns=[(cx, cy, carrier_yaw)], pad_level=TB_BASE
    )


# ---------------------------------------------------------------------------
# Maxon EC-i 52 electro-thermal stand-in
# ---------------------------------------------------------------------------

class MaxonECi52:
    """
    Temporary Maxon EC-i 52 (24 V, 9.42 A max continuous) current-from-torque
    + 1st-order lumped thermal ODE.

    # TODO(P1-AtGRU): replace with forecasting/motor_model.py
    """

    V_NOM = 24.0
    I_MAX_CONT = 9.42
    I_PEAK = 3.0 * 9.42      # driver current limit
    KT = 0.0412              # N*m/A (illustrative 24 V winding)
    R_TERM = 0.22            # ohm
    I_NOLOAD = 0.35          # A
    R_TH = 3.0               # K/W lumped (9.42 A continuous -> ~84 C at 25 C amb)
    TAU_TH = 45.0            # s (accelerated lumped winding+housing)
    T_AMB = 25.0             # C (thermally controlled drive bay)
    T_LIMIT = 85.0

    TAU_FILT = 0.15          # s driver current-sense filter

    def __init__(self, gear: float, eta: float):
        self.gear = gear
        self.eta = eta
        self.current = self.I_NOLOAD
        self.temp = self.T_AMB
        self.torque = 0.0  # filtered |output torque|

    def current_from_torque(self, tau_out: float) -> float:
        i = abs(tau_out) / (self.gear * self.eta * self.KT) + self.I_NOLOAD
        return float(min(i, self.I_PEAK))

    def step(self, tau_out: float, dt: float) -> None:
        self.torque += min(1.0, dt / self.TAU_FILT) * (abs(tau_out) - self.torque)
        self.current = self.current_from_torque(self.torque)
        p = self.current ** 2 * self.R_TERM
        self.temp += dt * (p * self.R_TH - (self.temp - self.T_AMB)) / self.TAU_TH


# ---------------------------------------------------------------------------
# Sensing, prediction, control
# ---------------------------------------------------------------------------

def cast_rangefinder_fan(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    origin: np.ndarray,
    yaw: float,
    body_exclude: int,
) -> List[Tuple[np.ndarray, np.ndarray, float, bool]]:
    """Forward fan of ``mj_ray`` casts. Returns (origin, end, distance, hit)."""
    results = []
    geomid = np.array([-1], dtype=np.int32)
    half = math.radians(RAY_FAN_DEG) / 2.0
    geomgroup = np.ones(6, dtype=np.uint8)
    for i in range(RAY_COUNT):
        t = i / max(RAY_COUNT - 1, 1)
        ang = yaw - half + t * 2.0 * half
        direction = np.array([math.cos(ang), math.sin(ang), -0.05], dtype=np.float64)
        direction /= np.linalg.norm(direction)
        dist = mujoco.mj_ray(model, data, origin, direction, geomgroup, 1, body_exclude, geomid)
        hit = 0.0 <= dist < RAY_MAX_DIST
        travel = float(dist) if hit else RAY_MAX_DIST
        results.append((origin.copy(), origin + direction * travel, travel, hit))
    return results


def predict_trajectory_kinematic(
    pos: np.ndarray,
    yaw: float,
    v_seq: np.ndarray,
    w_seq: np.ndarray,
    corridor_half_width: float,
    dt: float = TRAJ_DT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 1 unicycle rollout (pure-NumPy fallback) under a command schedule.

    Returns (centerline[N,3], yaws[N], half_widths[N]).

    Integration hook (see SCHEMA.md):
        # out = predictor.predict(telemetry_window, horizon_s=horizon_s)
        # centerline = out["pred_pose"][:, :3]; widths = out["uncertainty_radius"]
    """
    n = len(v_seq)
    center = np.zeros((n, 3))
    yaws = np.zeros(n)
    widths = np.zeros(n)
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    th = yaw
    for k in range(n):
        x += v_seq[k] * math.cos(th) * dt
        y += v_seq[k] * math.sin(th) * dt
        th += w_seq[k] * dt
        center[k] = (x, y, z)
        yaws[k] = th
        widths[k] = corridor_half_width * (1.0 + 0.06 * k * dt)
    return center, yaws, widths


def predict_trailer_kinematic(
    pos: np.ndarray,
    yaw: float,
    psi: float,
    v_seq: np.ndarray,
    w_seq: np.ndarray,
    dt: float = TRAJ_DT,
    M: float = -HITCH_X,
    L_hitch: float = TRAILER_L,
) -> Dict[str, np.ndarray]:
    """
    Articulated tractor-trailer (off-axle hitch) kinematic rollout.

        theta1_dot = (-v sin(psi) - M w cos(psi)) / L_hitch
        psi        = theta1 - theta0       (= hitch_angle, trailer rel. rover)

    Returns rover xy/yaw, trailer (axle-center) xy/yaw and psi arrays [N].
    """
    n = len(v_seq)
    out = {
        "rover_xy": np.zeros((n, 2)),
        "rover_yaw": np.zeros(n),
        "trailer_xy": np.zeros((n, 2)),
        "trailer_yaw": np.zeros(n),
        "psi": np.zeros(n),
    }
    x, y, th0 = float(pos[0]), float(pos[1]), yaw
    th1 = yaw + psi
    sub = 4
    h = dt / sub
    for k in range(n):
        v, w = float(v_seq[k]), float(w_seq[k])
        for _ in range(sub):
            ps = th1 - th0
            th1_dot = (-v * math.sin(ps) - M * w * math.cos(ps)) / L_hitch
            x += v * math.cos(th0) * h
            y += v * math.sin(th0) * h
            th0 += w * h
            th1 += th1_dot * h
            ps = float(np.clip(wrap_pi(th1 - th0), -HITCH_LIMIT, HITCH_LIMIT))
            th1 = th0 + ps
        hx = x - M * math.cos(th0)
        hy = y - M * math.sin(th0)
        out["rover_xy"][k] = (x, y)
        out["rover_yaw"][k] = th0
        out["trailer_xy"][k] = (hx - L_hitch * math.cos(th1), hy - L_hitch * math.sin(th1))
        out["trailer_yaw"][k] = th1
        out["psi"][k] = th1 - th0
    return out


def predict_pendulum_linear(
    theta: np.ndarray, theta_dot: np.ndarray, L_eff: float, taus: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Phase 1 linearized, stationary-pivot lunar pendulum (kept as the ablation
    baseline for AJ's PINN benchmark):  theta(t) = th0 cos(wn t) + thd0/wn sin(wn t),
    wn = sqrt(1.62 / L).  Returns (theta[N, 2], omega_n).
    """
    wn = math.sqrt(G_LUNAR / max(L_eff, 0.5))
    c = np.cos(wn * taus)[:, None]
    s = np.sin(wn * taus)[:, None]
    return theta[None, :] * c + (theta_dot[None, :] / wn) * s, wn


def predict_pendulum(
    r0: Sequence[float],
    v0: Sequence[float],
    L0: float,
    L_dot: float,
    pivots: np.ndarray,
    dt: float = TRAJ_DT,
    L_range: Tuple[float, float] = (0.3, 8.0),
) -> Dict[str, np.ndarray]:
    """
    Moving-pivot nonlinear spherical pendulum (RK4) - AJ's analytical PINN baseline.

    State: bob position relative to the boom tip ``r`` (|r| = L(t)) and its
    relative velocity ``v``. With pivot acceleration a_p(t) from slew / luff and
    a winch rate L_dot (Coriolis / radial term), the rope constraint gives

        r_dd   = g - a_p + lam * r                      (lam <= 0: pull-only rope)
        lam    = (L L_dd + L_dot^2 - |v|^2 - r . (g - a_p)) / L^2,   L_dd = 0

    integrated with classic RK4 + constraint projection (|r| = L, r.v = L L_dot).

    ``pivots``: boom-tip positions on a half-step grid, shape (2N + 1, 3),
    tau_j = j * dt / 2.  Returns dict with ``r`` (N, 3), ``bob`` (N, 3),
    ``sway`` (N, 2) projected angles (atan2(rx, -rz), atan2(ry, -rz)), ``L`` (N,).
    """
    tips = np.asarray(pivots, dtype=np.float64)
    m = len(tips)
    n = (m - 1) // 2
    h = 0.5 * dt
    acc = np.zeros_like(tips)
    if m >= 3:
        acc[1:-1] = (tips[2:] - 2.0 * tips[1:-1] + tips[:-2]) / (h * h)
        acc[0], acc[-1] = acc[1], acc[-2]
    ax, ay, az = acc[:, 0].tolist(), acc[:, 1].tolist(), acc[:, 2].tolist()
    gz = -G_LUNAR
    lo, hi = L_range

    def f(rx, ry, rz, vx, vy, vz, j, L, Ld):
        gx_, gy_, gz_ = -ax[j], -ay[j], gz - az[j]        # g - a_p
        lam = (Ld * Ld - (vx * vx + vy * vy + vz * vz) - (rx * gx_ + ry * gy_ + rz * gz_)) / (L * L)
        if lam > 0.0:
            lam = 0.0
        return vx, vy, vz, gx_ + lam * rx, gy_ + lam * ry, gz_ + lam * rz

    rx, ry, rz = (float(c) for c in r0)
    vx, vy, vz = (float(c) for c in v0)
    out_r = np.zeros((n, 3))
    out_L = np.zeros(n)
    L = float(np.clip(L0, lo, hi))
    for k in range(n):
        Ld = L_dot if lo < L + L_dot * dt < hi else 0.0
        Lm, L1 = L + 0.5 * Ld * dt, L + Ld * dt
        j0, j1, j2 = 2 * k, 2 * k + 1, 2 * k + 2
        k1 = f(rx, ry, rz, vx, vy, vz, j0, L, Ld)
        k2 = f(rx + h * k1[0], ry + h * k1[1], rz + h * k1[2],
               vx + h * k1[3], vy + h * k1[4], vz + h * k1[5], j1, Lm, Ld)
        k3 = f(rx + h * k2[0], ry + h * k2[1], rz + h * k2[2],
               vx + h * k2[3], vy + h * k2[4], vz + h * k2[5], j1, Lm, Ld)
        k4 = f(rx + dt * k3[0], ry + dt * k3[1], rz + dt * k3[2],
               vx + dt * k3[3], vy + dt * k3[4], vz + dt * k3[5], j2, L1, Ld)
        s6 = dt / 6.0
        rx += s6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        ry += s6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        rz += s6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        vx += s6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        vy += s6 * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4])
        vz += s6 * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5])
        L = L1
        # Constraint projection: |r| = L and radial velocity = L_dot.
        nr = math.sqrt(rx * rx + ry * ry + rz * rz) or 1e-9
        sc = L / nr
        rx, ry, rz = rx * sc, ry * sc, rz * sc
        vr = (vx * rx + vy * ry + vz * rz) / (L * L) - Ld / L
        vx, vy, vz = vx - vr * rx, vy - vr * ry, vz - vr * rz
        out_r[k] = (rx, ry, rz)
        out_L[k] = L
    dz = np.minimum(out_r[:, 2], -1e-6)
    sway = np.column_stack([np.arctan2(out_r[:, 0], -dz), np.arctan2(out_r[:, 1], -dz)])
    return {"r": out_r, "bob": tips[2::2][:n] + out_r, "sway": sway, "L": out_L}


def predict_docking_alignment(
    tp: Dict[str, np.ndarray],
    v_cmd: float,
    berms: Sequence[Tuple[float, float, float, float]],
    k_commit: int = 10_000,
) -> Dict[str, float]:
    """
    Project the articulated rollout onto the habitat docking gate (x = TA_DOCK_FACE_X).

    Returns predicted arrival lateral / yaw error at the gate (``pred_lat_err``,
    ``pred_yaw_err``), whether the gate is reached within the horizon, and a
    status: 0 green (within |lat| < 0.35 m, |yaw| < 8 deg), 1 amber (correction
    needed), 2 red (jackknife |psi| > 35 deg or berm / habitat-wall collision).
    """
    xy, yaw, psi = tp["trailer_xy"], tp["trailer_yaw"], tp["psi"]
    hx = xy[:, 0] - TRAILER_HATCH_OFF * np.cos(yaw)
    hy = xy[:, 1] - TRAILER_HATCH_OFF * np.sin(yaw)
    gate = TA_DOCK_FACE_X
    reached = False
    k_hit = len(hx) - 1
    lat, yerr = float(hy[-1] - TA_DOCK_Y), float(wrap_pi(yaw[-1]))
    cross = np.nonzero(hx <= gate + 0.06)[0]
    if len(cross):
        k_hit = int(cross[0])
        reached = True
        lat, yerr = float(hy[k_hit] - TA_DOCK_Y), float(wrap_pi(yaw[k_hit]))
    elif v_cmd < -0.02 and math.cos(yaw[-1]) > 0.3:
        s = (hx[-1] - gate) / math.cos(yaw[-1])  # straight-line extrapolation
        lat = float(hy[-1] - s * math.sin(yaw[-1]) - TA_DOCK_Y)
    # Jackknife risk over the already-committed window (t -> t + latency).
    k_j = max(0, min(k_hit, k_commit))
    psi_max = float(np.max(np.abs(psi[: k_j + 1]))) if len(psi) else 0.0
    collide = False
    for k in range(0, k_hit + 1, 3):
        for (x0, y0, x1, y1) in berms:
            if float(_segment_distance(np.array(xy[k, 0]), np.array(xy[k, 1]), x0, y0, x1, y1)) < TRAILER_HALF_W + 0.25:
                collide = True
                break
    if reached and abs(lat) > 0.60:  # module would strike the habitat wall / collar
        collide = True
    ok = abs(lat) < DOCK_LAT_TOL and abs(math.degrees(yerr)) < DOCK_YAW_TOL_DEG
    if collide or math.degrees(psi_max) > HITCH_GAUGE_RED:
        status = 2.0
    elif ok:
        status = 0.0
    else:
        status = 1.0
    return {
        "pred_lat_err": lat, "pred_yaw_err": yerr, "reached": float(reached),
        "k_hit": float(k_hit), "status": status, "psi_max": psi_max,
        "hatch_xy": np.column_stack([hx, hy]),
    }


def random_waypoint(rng: np.random.Generator, margin: float = 6.0) -> np.ndarray:
    return np.array(
        [
            rng.uniform(-TERRAIN_HALF_X + margin, TERRAIN_HALF_X - margin),
            rng.uniform(-TERRAIN_HALF_Y + margin, TERRAIN_HALF_Y - margin),
            0.0,
        ],
        dtype=np.float64,
    )


class CommandDelayBuffer:
    """
    Timestamped ring buffer emulating the Earth-Moon command uplink.

    ``output(t, latency)`` returns the most recent operator input issued at or
    before ``t - latency`` (a zero input before any command has "arrived").
    ``schedule()`` exposes the already-issued-but-not-yet-executed commands so
    predictive overlays can show where queued commands will take the rover.
    # TODO(STP-ROS): swap for the ROS 2 Latency & Comm-Loss Node.
    """

    def __init__(self, max_age_s: float = LATENCY_MAX + 2.0):
        self.times: Deque[float] = collections.deque()
        self.items: Deque[OperatorInput] = collections.deque()
        self.max_age = max_age_s

    def clear(self) -> None:
        self.times.clear()
        self.items.clear()

    def push(self, t: float, op: OperatorInput) -> None:
        self.times.append(t)
        self.items.append(op)
        while len(self.times) > 2 and self.times[1] < t - self.max_age:
            self.times.popleft()
            self.items.popleft()

    def at(self, t_query: float) -> OperatorInput:
        if not self.times or self.times[0] > t_query + 1e-9:
            return OperatorInput()
        idx = bisect.bisect_right(list(self.times), t_query + 1e-9) - 1
        return self.items[max(idx, 0)]

    def output(self, t: float, latency: float) -> OperatorInput:
        return self.at(t - latency)

    def schedule(self, t: float, latency: float, n: int, dt: float) -> List[OperatorInput]:
        last = self.items[-1] if self.items else OperatorInput()
        times = list(self.times)
        out = []
        for k in range(n):
            tq = t + (k + 1) * dt - latency
            if tq >= t or not times:
                out.append(last)
            elif times[0] > tq + 1e-9:
                out.append(OperatorInput())
            else:
                idx = bisect.bisect_right(times, tq + 1e-9) - 1
                out.append(self.items[idx])
        return out


class FleetController:
    """
    Autonomous wander + hazard avoidance, with per-rover MANUAL override,
    HOLD (parked) and DEMO (scripted on-board maneuver) modes.
    """

    def __init__(self, n_rovers: int, rng: np.random.Generator, variants: Sequence[str]):
        self.rng = rng
        self.rovers: List[RoverState] = [
            RoverState(
                index=i,
                body_name=f"r{i}_chassis",
                waypoint=random_waypoint(rng),
                variant=variants[i],
            )
            for i in range(n_rovers)
        ]
        self.selected = 0
        self.latency_s = LATENCY_DEFAULT
        self.latency_buffer_ok = True

    def bind(self, model: mujoco.MjModel) -> None:
        for rover in self.rovers:
            p = f"r{rover.index}"
            rover.body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, rover.body_name)
            rover.lidar_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{p}_lidar")
            rover.imu_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{p}_imu")
            jid = model.body_jntadr[rover.body_id]
            rover.qpos_adr = int(model.jnt_qposadr[jid])
            rover.qvel_adr = int(model.jnt_dofadr[jid])
            rover.act_ids, rover.act_sides, rover.wheel_dofs = [], [], []
            for side in ("L", "R"):
                for wi in range(3):
                    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}_w{side}{wi}_act")
                    jw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{p}_w{side}{wi}_j")
                    rover.act_ids.append(aid)
                    rover.act_sides.append(side)
                    rover.wheel_dofs.append(int(model.jnt_dofadr[jw]))
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"{p}_acc")
            rover.acc_adr = int(model.sensor_adr[sid])
            sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, f"{p}_gyro")
            rover.gyro_adr = int(model.sensor_adr[sid])

    def select(self, index: int) -> None:
        if 0 <= index < len(self.rovers):
            self.selected = index

    def cycle(self) -> None:
        self.selected = (self.selected + 1) % len(self.rovers)

    def set_latency(self, value: float) -> None:
        self.latency_s = float(np.clip(value, LATENCY_MIN, LATENCY_MAX))

    def nudge_latency(self, delta: float) -> None:
        self.set_latency(self.latency_s + delta)

    def brake(self, to_mode: str) -> None:
        rover = self.rovers[self.selected]
        rover.cmd.left = rover.cmd.right = 0.0
        rover.cmd.mode = to_mode
        if to_mode == "AUTO":
            rover.waypoint = random_waypoint(self.rng)

    def sense(self, model: mujoco.MjModel, data: mujoco.MjData, ray_cache: dict) -> None:
        for rover in self.rovers:
            rover.pos = data.xpos[rover.body_id].copy()
            rover.mat = data.xmat[rover.body_id].reshape(3, 3).copy()
            rover.yaw = yaw_from_mat(rover.mat)
            origin = data.site_xpos[rover.lidar_site].copy()
            rays = cast_rangefinder_fan(model, data, origin, rover.yaw, rover.body_id)
            ray_cache[rover.index] = rays
            rover.min_range = min((r[2] for r in rays), default=RAY_MAX_DIST)
            vel = data.qvel[rover.qvel_adr : rover.qvel_adr + 3]
            rover.speed = float(math.hypot(vel[0], vel[1]))
            rover.v_body = float(rover.mat[:, 0] @ vel)

    def update(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        ray_cache: dict,
        applied: OperatorInput,
        demo_vw: Optional[Tuple[float, float]],
    ) -> None:
        self.sense(model, data, ray_cache)
        sel = self.rovers[self.selected]
        if applied.drive_active:
            sel.cmd.mode = "MANUAL"
            sel.cmd.left, sel.cmd.right = vw_to_wheels(applied.v, applied.w)
        elif sel.cmd.mode == "MANUAL":
            sel.cmd.left = sel.cmd.right = 0.0  # hold-to-drive

        for rover in self.rovers:
            mode = rover.cmd.mode
            if mode == "MANUAL":
                continue
            if mode == "HOLD":
                rover.cmd.left = rover.cmd.right = 0.0
                continue
            if mode == "DEMO":
                v, w = demo_vw if demo_vw is not None else (0.0, 0.0)
                rover.cmd.left, rover.cmd.right = vw_to_wheels(v, w)
                continue
            self._auto_wander(rover, ray_cache[rover.index])

    def _auto_wander(self, rover: RoverState, rays) -> None:
        pos = rover.pos
        to_wp = rover.waypoint[:2] - pos[:2]
        if float(np.linalg.norm(to_wp)) < WAYPOINT_REACH:
            rover.waypoint = random_waypoint(self.rng)
            to_wp = rover.waypoint[:2] - pos[:2]
        desired_yaw = math.atan2(to_wp[1], to_wp[0])
        err = wrap_pi(desired_yaw - rover.yaw)

        for other in self.rovers:
            if other.index == rover.index:
                continue
            delta = pos[:2] - other.pos[:2]
            d = float(np.linalg.norm(delta))
            if 1e-3 < d < 4.5:
                away = math.atan2(delta[1], delta[0])
                blend = max(0.0, 1.0 - d / 4.5)
                away_err = wrap_pi(away - rover.yaw)
                err = (1 - 0.55 * blend) * err + 0.55 * blend * away_err

        cruise = AUTO_CRUISE
        if rover.min_range < HAZARD_STOP:
            cruise = 0.2
            left_clear = np.mean([rays[i][2] for i in range(RAY_COUNT // 2)])
            right_clear = np.mean([rays[i][2] for i in range(RAY_COUNT // 2, RAY_COUNT)])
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
        # Wheel-acceleration soft start (no wheel-hop at t = 0 in 1.62 m/s^2 gravity).
        dmax = AUTO_WHEEL_ACCEL * FRAME_DT
        tl, tr = cruise - WANDER_TURN_GAIN * turn, cruise + WANDER_TURN_GAIN * turn
        rover.cmd.left += float(np.clip(tl - rover.cmd.left, -dmax, dmax))
        rover.cmd.right += float(np.clip(tr - rover.cmd.right, -dmax, dmax))

    def write_controls(self, data: mujoco.MjData) -> None:
        for rover in self.rovers:
            for aid, side in zip(rover.act_ids, rover.act_sides):
                data.ctrl[aid] = rover.cmd.left if side == "L" else rover.cmd.right


# ---------------------------------------------------------------------------
# Scenario rigs (trailer / crane)
# ---------------------------------------------------------------------------

class TrailerRig:
    """Scenario A measurement helper around the r0 hitch joints."""

    def __init__(self, model: mujoco.MjModel):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hitch_yaw")
        jp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "hitch_pitch")
        self.q_yaw = int(model.jnt_qposadr[j])
        self.q_pitch = int(model.jnt_qposadr[jp])
        self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trailer")
        self.center_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "trailer_center")
        self.rear_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "trailer_rear")
        self.hitch_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hitch_site")
        self.hatch_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "trailer_hatch")
        self.strobes = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, n) for n in ("tr_strobe_L", "tr_strobe_R")]
        self.lamp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_LIGHT, "tr_reverse_lamp")
        self.beacons = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"hab_beacon_{k}") for k in range(4)]
        self.psi = 0.0
        self.pitch = 0.0
        self.center = np.zeros(3)
        self.hitch = np.zeros(3)
        self.hatch = np.zeros(3)
        self.yaw = 0.0
        self.mat = np.eye(3)
        self.rear_rays: list = []
        self.dock_lat = 0.0
        self.dock_yaw = 0.0
        self.dock_gap = 99.0
        self.docked = False
        self.docked_time = 0.0
        self.min_gap = 99.0
        self.best_lat = 99.0
        self.best_yaw = 99.0

    def measure(self, model, data, rover_speed: float = 0.0) -> None:
        self.psi = float(data.qpos[self.q_yaw])
        self.pitch = float(data.qpos[self.q_pitch])
        self.center = data.site_xpos[self.center_site].copy()
        self.hitch = data.site_xpos[self.hitch_site].copy()
        self.hatch = data.site_xpos[self.hatch_site].copy()
        self.mat = data.xmat[self.body].reshape(3, 3).copy()
        self.yaw = yaw_from_mat(self.mat)
        origin = data.site_xpos[self.rear_site].copy()
        self.rear_rays = cast_rangefinder_fan(model, data, origin, self.yaw + math.pi, self.body)
        self.dock_lat = float(self.hatch[1] - TA_DOCK_Y)
        self.dock_yaw = float(wrap_pi(self.yaw))
        self.dock_gap = float(self.hatch[0] - TA_DOCK_FACE_X)
        within = (
            self.dock_gap < DOCK_GAP_TOL
            and abs(self.dock_lat) < DOCK_LAT_TOL
            and abs(math.degrees(self.dock_yaw)) < DOCK_YAW_TOL_DEG
        )
        self.docked = within and rover_speed < 0.05
        self.docked_time = self.docked_time + FRAME_DT if self.docked else 0.0
        if self.dock_gap < self.min_gap:
            self.min_gap = self.dock_gap
            self.best_lat, self.best_yaw = self.dock_lat, self.dock_yaw


class CraneRig:
    """Scenario B boom servo targets, tendon-limit hoist, and sway estimation."""

    def __init__(self, model: mujoco.MjModel):
        jy = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "boom_yaw")
        jp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "boom_pitch")
        self.q_yaw, self.q_pitch = int(model.jnt_qposadr[jy]), int(model.jnt_qposadr[jp])
        self.d_yaw, self.d_pitch = int(model.jnt_dofadr[jy]), int(model.jnt_dofadr[jp])
        self.a_yaw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_boom_yaw")
        self.a_pitch = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_boom_pitch")
        self.tendon = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, "hoist_cable")
        self.a_hoist = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, "act_hoist")
        self.tip_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "boom_tip")
        self.top_site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "hook_eye")
        self.payload = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "payload")
        self.hook = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hook")
        self.eq_latch = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY, "hook_latch")
        jf = model.body_jntadr[self.payload]
        self.q_payload = int(model.jnt_qposadr[jf])
        self.d_payload = int(model.jnt_dofadr[jf])
        ga, gn = model.body_geomadr[self.payload], model.body_geomnum[self.payload]
        self.payload_geoms = set(range(ga, ga + gn))
        self.bed_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "r0_bed")
        self.bed_geoms = {self.bed_geom} | {
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"r0_chock_{k}") for k in range(4)
        }
        self.stage_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "stage_deck")
        self.lander = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "lander")
        self.yaw_target = BOOM_YAW0
        self.pitch_target = BOOM_PITCH0
        self.cable = 2.0
        self.hoist_rate = 0.0       # actual (ramped)
        self.cmd_slew = 0.0
        self.cmd_luff = 0.0
        self.cmd_hoist = 0.0
        self.tension = 0.0
        self.tension_acc = 0.0
        self.tension_n = 0
        self.sway = np.zeros(2)
        self.sway_dot = np.zeros(2)
        self.tip = np.zeros(3)
        self.top = np.zeros(3)       # hook eye (cable attach)
        self.r_rel = np.array([0.0, 0.0, -1.0])
        self.v_rel = np.zeros(3)
        self.payload_pos = np.zeros(3)
        self.payload_vel = np.zeros(3)
        self.payload_mat = np.eye(3)
        self.boom_yaw = BOOM_YAW0
        self.boom_pitch = BOOM_PITCH0
        self.boom_rate = 0.0
        self.yaw_rate = 0.0
        self.pitch_rate = 0.0
        self.ten_length = 2.0
        self.slack = 0.0
        self.payload_contact_other = False
        self.payload_on_bed = False
        self.payload_on_stage = True
        self.bed_top_z = 0.0
        self.hoist_motor = MaxonECi52(gear=120.0, eta=0.70)
        self._prev_r: Optional[np.ndarray] = None
        self._prev_sway: Optional[np.ndarray] = None
        # Offload event metrics (smoke test / report)
        self.liftoff_t: Optional[float] = None
        self.touchdown_t: Optional[float] = None
        self.touchdown_vz = 0.0
        self.touchdown_local = np.zeros(2)
        self.release_t: Optional[float] = None
        self.max_sway_deg = 0.0

    @property
    def latched(self) -> bool:
        return self.eq_latch >= 0 and bool(self._data.eq_active[self.eq_latch])

    def initialize(self, model, data) -> None:
        self._data = data
        data.qpos[self.q_yaw] = BOOM_YAW0
        data.qpos[self.q_pitch] = BOOM_PITCH0
        data.ctrl[self.a_yaw] = BOOM_YAW0
        data.ctrl[self.a_pitch] = BOOM_PITCH0
        mujoco.mj_forward(model, data)
        # Payload rests on the staging pad; the cable starts just taut (0 N).
        self.cable = float(data.ten_length[self.tendon])
        data.ctrl[self.a_hoist] = self.cable
        mujoco.mj_forward(model, data)

    def set_latch(self, on: bool, t: float = 0.0) -> bool:
        """Latch (weld hook rig to module) or release. Re-latch needs the hook on the lugs."""
        d = self._data
        if on == self.latched:
            return False
        if on:
            want = self.payload_pos + self.payload_mat @ np.array([0.0, 0.0, HOOK_ABOVE_COM])
            if float(np.linalg.norm(d.xpos[self.hook] - want)) > 0.20:
                return False
        else:
            self.release_t = t
        d.eq_active[self.eq_latch] = 1 if on else 0
        return True

    def set_command(self, slew: float, luff: float, hoist: float) -> None:
        self.cmd_slew, self.cmd_luff, self.cmd_hoist = slew, luff, hoist

    def pre_frame(self, data) -> None:
        self.yaw_target = float(np.clip(self.yaw_target + self.cmd_slew * FRAME_DT, *BOOM_YAW_RANGE))
        self.pitch_target = float(np.clip(self.pitch_target + self.cmd_luff * FRAME_DT, *BOOM_PITCH_RANGE))
        data.ctrl[self.a_yaw] = self.yaw_target
        data.ctrl[self.a_pitch] = self.pitch_target
        self.tension_acc = 0.0
        self.tension_n = 0

    def pre_substep(self, data) -> None:
        target = self.cmd_hoist
        if (self.cable >= CABLE_RANGE[1] and target > 0) or (self.cable <= CABLE_RANGE[0] and target < 0):
            target = 0.0
        dv = float(np.clip(target - self.hoist_rate, -HOIST_ACCEL * PHYS_DT, HOIST_ACCEL * PHYS_DT))
        self.hoist_rate += dv
        self.cable = float(np.clip(self.cable + self.hoist_rate * PHYS_DT, *CABLE_RANGE))
        # velocity feed-forward cancels the kv * ten_velocity bias while reeling
        data.ctrl[self.a_hoist] = self.cable + HOIST_KV * self.hoist_rate / HOIST_KP

    def post_substep(self, data) -> None:
        f = max(0.0, -float(data.actuator_force[self.a_hoist]))  # rope tension (N)
        self.tension_acc += f
        self.tension_n += 1

    @property
    def L_eff(self) -> float:
        """Pendulum length: cable + hook-eye -> combined COM offset."""
        return max(float(np.linalg.norm(self.r_rel)), 0.5)

    def measure(self, model, data, t: float = 0.0) -> None:
        self.tension = self.tension_acc / max(self.tension_n, 1)
        self.boom_yaw = float(data.qpos[self.q_yaw])
        self.boom_pitch = float(data.qpos[self.q_pitch])
        self.yaw_rate = float(data.qvel[self.d_yaw])
        self.pitch_rate = float(data.qvel[self.d_pitch])
        self.boom_rate = float(math.hypot(self.yaw_rate, self.pitch_rate))
        self.tip = data.site_xpos[self.tip_site].copy()
        self.top = data.site_xpos[self.top_site].copy()
        self.payload_pos = data.xpos[self.payload].copy()
        self.payload_mat = data.xmat[self.payload].reshape(3, 3).copy()
        self.payload_vel = data.qvel[self.d_payload : self.d_payload + 3].copy()
        self.ten_length = float(data.ten_length[self.tendon])
        self.slack = max(0.0, self.cable - self.ten_length)
        # Pendulum vector: boom tip -> combined COM (module + latched rig). This
        # is the slow spherical-pendulum mode (the rope / rig rotation about the
        # hook eye is a fast, nearly collinear mode).
        if self.latched:
            com = (PAYLOAD_MASS * data.xipos[self.payload] + HOOK_MASS * data.xipos[self.hook]) / (PAYLOAD_MASS + HOOK_MASS)
        else:
            com = data.xipos[self.hook]
        d = com - self.tip
        if self._prev_r is not None:
            self.v_rel = 0.6 * self.v_rel + 0.4 * (d - self._prev_r) / FRAME_DT
        self._prev_r = d.copy()
        self.r_rel = d
        dz = min(d[2], -1e-6)
        sway = np.array([math.atan2(d[0], -dz), math.atan2(d[1], -dz)])
        if self._prev_sway is not None:
            raw = (sway - self._prev_sway) / FRAME_DT
            self.sway_dot = 0.5 * self.sway_dot + 0.5 * raw
        self._prev_sway = sway
        self.sway = sway
        self.hoist_motor.step(self.tension * HOIST_DRUM_R, FRAME_DT)
        other = on_bed = on_stage = False
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in self.payload_geoms or g2 in self.payload_geoms:
                g_other = g2 if g1 in self.payload_geoms else g1
                if g_other in self.bed_geoms:
                    on_bed = True
                elif g_other == self.stage_geom:
                    on_stage = True
                elif g_other not in self.payload_geoms:
                    other = True
        if on_bed and not self.payload_on_bed and self.touchdown_t is None:
            self.touchdown_t = t
            self.touchdown_vz = float(self.payload_vel[2])
            bc = data.geom_xpos[self.bed_geom]
            bm = data.geom_xmat[self.bed_geom].reshape(3, 3)
            self.touchdown_local = (bm.T @ (self.payload_pos - bc))[:2].copy()
        if self.payload_on_stage and not on_stage and self.liftoff_t is None and t > 0.0:
            self.liftoff_t = t
        self.payload_contact_other = other
        self.payload_on_bed = on_bed
        self.payload_on_stage = on_stage
        self.bed_top_z = float(data.geom_xpos[self.bed_geom][2] + CARRIER_BED[2])
        if self.latched and not on_bed and not on_stage:
            self.max_sway_deg = max(self.max_sway_deg, math.degrees(math.hypot(*self.sway)))

    @property
    def idle(self) -> bool:
        return (
            abs(self.cmd_slew) + abs(self.cmd_luff) < 1e-9
            and abs(self.hoist_rate) < 1e-3
            and self.boom_rate < 0.01
        )


# ---------------------------------------------------------------------------
# Scripted demo maneuvers (deterministic, on-board: never delayed)
# ---------------------------------------------------------------------------

def _hitch_track_w(v: float, psi: float, psi_ref: float, k: float) -> float:
    """Yaw-rate command so that psi_dot = k (psi_ref - psi) (kinematic inverse)."""
    M, L = -HITCH_X, TRAILER_L
    w = -(k * (psi_ref - psi) + v * math.sin(psi) / L) / (1.0 + M * math.cos(psi) / L)
    return float(np.clip(w, -0.45, 0.45))


TRAILER_DEMO_PERIOD = 36.0


@dataclass
class DemoState:
    """Persistent memory of the scripted on-board maneuvers."""

    docked: bool = False
    stage: str = ""
    vp_t: float = 0.0          # crane anti-sway pivot tangential speed (m/s)
    vp_r: float = 0.0          # radial
    released: bool = False
    stage_t0: float = 0.0
    lift_target: float = 0.0
    slew_y0: float = BOOM_YAW0
    yaw_off: float = 0.0


def trailer_demo_command(
    t: float, rover: "RoverState", tr: "TrailerRig", st: DemoState
) -> Tuple[float, float, str]:
    """
    Scenario A: ~16 s reverse S-curve docking into the habitat airlock, then a
    forward pull-out to the opposite lateral offset (36 s loop).

    Cascaded closed-loop backing controller (reversing is open-loop unstable):
      1. trailer heading ref  th1_ref = atan2(y_trailer - y_dock, Ld)   (pure pursuit, backwards)
      2. hitch-angle ref       psi_ref = K_th * (th1_ref - th1)          (|psi_ref| <= 34 deg)
      3. hitch tracking        w = -(k e + v sin psi / L) / (1 + M cos psi / L)
    """
    cyc = int(t // TRAILER_DEMO_PERIOD)
    tau = t - cyc * TRAILER_DEMO_PERIOD
    if tau < 0.3:
        st.docked = False
        return 0.0, 0.0, "settle"
    if tau < 19.0:
        if st.docked or tr.dock_gap <= 0.09:
            st.docked = True
            return 0.0, 0.0, "DOCKED - latch" if tr.docked else "docking"
        gap = max(tr.dock_gap, 0.0)
        ramp = min(1.0, (tau - 0.3) / 1.2)
        v = -ramp * float(np.clip(math.sqrt(2.0 * 0.11 * gap), 0.09, 0.52))  # constant-decel approach
        y_c = tr.center[1] - TA_DOCK_Y
        th1_ref = math.atan2(y_c, 1.55)
        psi_ref = float(np.clip(2.6 * wrap_pi(th1_ref - tr.yaw), -0.60, 0.60))
        w = _hitch_track_w(v, tr.psi, psi_ref, 2.4)
        label = "reverse S-curve" if gap > 2.2 else "final alignment"
        return v, w, label
    if tau < 21.0:
        return 0.0, 0.0, "DOCKED - latch" if tr.docked else "hold"
    st.docked = False
    if tau < 34.5:
        y_ref = TA_SPAWN[1] * (-1.0 if cyc % 2 == 0 else 1.0)
        if rover.pos[0] >= TA_SPAWN[0]:
            return 0.0, 0.0, "hold"
        th_ref = math.atan2(y_ref - rover.pos[1], 2.6)
        w = float(np.clip(1.4 * wrap_pi(th_ref - rover.yaw), -0.40, 0.40))
        return 0.40, w, "pull forward"
    return 0.0, 0.0, "hold"


CRANE_DEMO_LIFT = 0.90   # m reeled in during pickup
CRANE_SLEW_T = 6.0
CRANE_SLEW_QSWAY = 0.6     # LQR sway weight while slewing (lets 6-14 deg sway build)
CRANE_SETTLE_QSWAY = 12.0  # anti-sway settle / lowering
_LQR_CACHE: Dict[Tuple[float, float], np.ndarray] = {}


def antisway_gain(L: float, q_sway: float) -> np.ndarray:
    """
    Per-axis LQR anti-sway gain for a moving-pivot pendulum (small angle):
        state s = [pivot err, pivot vel, bob offset q, q_dot], input u = pivot accel
        q_dd = -(g / L) q - u
    Discrete Riccati solved by fixed-point iteration (pure NumPy), cached per L.
    """
    key = (round(L, 1), q_sway)
    K = _LQR_CACHE.get(key)
    if K is not None:
        return K
    dt = FRAME_DT
    Lc = max(key[0], 0.5)
    A = np.array([[1, dt, 0, 0], [0, 1, 0, 0], [0, 0, 1, dt], [0, 0, -G_LUNAR / Lc * dt, 1]], dtype=np.float64)
    B = np.array([[0.0], [dt], [0.0], [-dt]])
    Q = np.diag([3.0, 1.5, q_sway, 0.4 * q_sway])
    Rw = np.array([[3.0]])
    P = Q.copy()
    for _ in range(3000):
        BtP = B.T @ P
        Kd = np.linalg.solve(Rw + BtP @ B, BtP @ A)
        Pn = Q + A.T @ P @ (A - B @ Kd)
        if np.max(np.abs(Pn - P)) < 1e-9 * max(1.0, np.max(np.abs(P))):
            P = Pn
            break
        P = Pn
    K = np.linalg.solve(Rw + B.T @ P @ B, B.T @ P @ A).reshape(4)
    _LQR_CACHE[key] = K
    return K


def crane_demo_command(t: float, c: "CraneRig", st: DemoState) -> Tuple[float, float, float, str, str]:
    """
    Scenario B full offload (~18 s), returns (slew, luff, hoist, phase, action):
      0-3 s   lift off the lander staging pad
      3-9 s   slew over the carrier (1 - cos velocity profile -> 6-14 deg lunar sway)
      9-12 s  anti-sway settle (pivot accel = 2 zeta sqrt(g/L) * bob rel. velocity)
      12-16 s controlled lowering + soft touchdown (creep in the last 0.10 m)
      16-18 s hook release + reel-in clear;  then hold ("offload complete")
    """
    action = ""
    if t < 0.4:
        st.lift_target = c.cable - CRANE_DEMO_LIFT
        st.slew_y0 = c.yaw_target
        return 0.0, 0.0, 0.0, "settle", action
    if t < 3.0:
        h = -0.45 if c.cable > st.lift_target + 0.01 else 0.0
        return 0.0, 0.0, h, "1 lift off staging pad", action
    R = max(1.0, float(math.hypot(*(c.tip[:2] - LANDER_XY))))
    R0 = float(math.hypot(*crane_tip_offset(BOOM_YAW_CARRIER, BOOM_PITCH0)[:2]))
    L = c.L_eff
    yaw = c.boom_yaw
    t_hat = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    r_hat = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    swinging = c.latched and not c.payload_on_bed
    slewing = t < 3.0 + CRANE_SLEW_T
    # Reference: 1 - cos slew plan (tangential), fixed drop radius (radial).
    if slewing:
        tau, T = t - 3.0, CRANE_SLEW_T
        dy = BOOM_YAW_CARRIER - st.slew_y0
        w2 = 2.0 * math.pi / T
        y_ref = st.slew_y0 + dy * (tau / T - math.sin(w2 * tau) / w2 / T)
        v_ref = dy / T * (1.0 - math.cos(w2 * tau)) * R
        a_ref = dy / T * w2 * math.sin(w2 * tau) * R
    else:
        y_ref, v_ref, a_ref = BOOM_YAW_CARRIER, 0.0, 0.0
    Kt = antisway_gain(L, CRANE_SLEW_QSWAY if slewing else CRANE_SETTLE_QSWAY)
    Kr = antisway_gain(L, CRANE_SETTLE_QSWAY)
    q_t = float(c.r_rel @ t_hat) if swinging else 0.0
    qd_t = float(c.v_rel @ t_hat) if swinging else 0.0
    q_r = float(c.r_rel @ r_hat) if swinging else 0.0
    qd_r = float(c.v_rel @ r_hat) if swinging else 0.0
    dR_dp = -BOOM_LEN * math.sin(c.boom_pitch)
    s_t = np.array([wrap_pi(yaw - y_ref) * R, c.yaw_rate * R - v_ref, q_t, qd_t])
    s_r = np.array([R - R0, c.pitch_rate * dR_dp, q_r, qd_r])
    u_t = a_ref - float(Kt @ s_t)
    u_r = -float(Kr @ s_r)
    st.vp_t = float(np.clip(st.vp_t + FRAME_DT * float(np.clip(u_t, -0.8, 0.8)), -0.6, 0.6))
    st.vp_r = float(np.clip(st.vp_r + FRAME_DT * float(np.clip(u_r, -0.5, 0.5)), -0.3, 0.3))
    # Servo targets lead the measured boom so the commanded tip speed is realized.
    slew = st.vp_t / R + 3.0 * (yaw - c.yaw_target)
    luff = st.vp_r / dR_dp + 3.0 * (c.boom_pitch - c.pitch_target)
    slew, luff = float(np.clip(slew, -0.35, 0.35)), float(np.clip(luff, -0.12, 0.12))
    # Hoist compensation: luffing moves the tip vertically (dz/dp = L_boom cos p);
    # reel so the module height is unchanged by the radial anti-sway action.
    h_comp = (BOOM_LEN * math.cos(c.boom_pitch) + BOOM_TIP_DROP * math.sin(c.boom_pitch)) * c.pitch_rate
    if slewing:
        return slew, luff, h_comp, "2 slew over carrier", action
    if t < 12.0:
        return slew, luff, h_comp, "3 anti-sway settle", action
    if c.latched:
        bottom = c.payload_pos[2] - PAYLOAD_HH
        clear = bottom - c.bed_top_z
        if not c.payload_on_bed and c.touchdown_t is None:
            h = 0.38 if clear > 0.22 else 0.10
            return slew, luff, h + h_comp, "4 controlled lowering", action
        # touchdown: pay out a little slack, then release once unloaded
        if c.slack < 0.06:
            return 0.0, 0.0, 0.08, "4 soft touchdown", action
        if c.tension < 8.0 and t - (c.touchdown_t or t) > 0.3:
            action = "release"
        return 0.0, 0.0, 0.0, "5 touchdown - release", action
    if c.release_t is not None and t - c.release_t < 1.8:
        return 0.0, 0.0, -0.22, "5 hook release / clear", action
    return 0.0, 0.0, 0.0, "offload complete", action


# ---------------------------------------------------------------------------
# Optional learned forecaster seam
# ---------------------------------------------------------------------------

class Forecaster:
    """
    Thin wrapper around the optional `forecasting.VISORPredictor`.

    Returns None (-> analytical fallback) when PyTorch / weights are missing or
    any inference call fails, so visor.py always runs on mujoco + numpy only.
    """

    def __init__(self, checkpoint: Optional[str]):
        self.predictor = None
        self.note = "analytical NumPy fallback"
        if VISORPredictor is not None and checkpoint:
            try:
                self.predictor = VISORPredictor(checkpoint, device="auto")
                self.note = f"VISORPredictor ({checkpoint})"
            except Exception as exc:  # pragma: no cover
                self.note = f"analytical fallback (predictor init failed: {exc})"

    def rover_path(self, window: np.ndarray, horizon_s: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.predictor is None or window.shape[0] < WINDOW_STEPS:
            return None
        try:
            out = self.predictor.predict(window, horizon_s=horizon_s)
            return np.asarray(out["pred_pose"])[:, :3], np.asarray(out["uncertainty_radius"])
        except Exception:  # pragma: no cover
            self.predictor = None
            self.note = "analytical fallback (predict() failed)"
            return None


class _NullBridge:
    """Built-in no-op bridge (used if the optional ``bridges/`` package is absent)."""

    name = "none"

    def publish_telemetry(self, row, t=0.0):
        pass

    def poll_commands(self, t=0.0):
        return []

    def publish_overlay_summary(self, overlay, t=0.0):
        pass

    def get_comms_status(self, t=0.0):
        return {"link": "local", "bridge": "none"}

    def close(self):
        pass


def make_bridge(kind: str = "none", endpoint: Optional[str] = None, seed: int = 0):
    """
    ``--bridge none|ros2|stp``. Optional transports are imported lazily so the
    default run never touches rclpy / sockets; any failure degrades to ``none``.
    """
    kind = (kind or "none").lower()
    if kind == "none":
        return _NullBridge()
    try:
        sys.path.insert(0, str(ROOT))
        from bridges import create_bridge  # type: ignore
        return create_bridge(kind, endpoint=endpoint, seed=seed)
    except Exception as exc:
        print(f"[VISOR] --bridge {kind} unavailable ({exc}); continuing standalone (--bridge none)")
        return _NullBridge()


# ---------------------------------------------------------------------------
# Trial metrics + CSV writers
# ---------------------------------------------------------------------------

class EdgeCounter:
    """Counts rising edges of named boolean conditions (optional debounce)."""

    def __init__(self):
        self.timer: Dict[str, float] = {}
        self.latched: Dict[str, bool] = {}
        self.count = 0

    def update(self, flags: Dict[str, bool], dt: float, hold_s: Dict[str, float]) -> None:
        for name, active in flags.items():
            if active:
                self.timer[name] = self.timer.get(name, 0.0) + dt
                if not self.latched.get(name, False) and self.timer[name] >= hold_s.get(name, 0.0):
                    self.latched[name] = True
                    self.count += 1
            else:
                self.timer[name] = 0.0
                self.latched[name] = False


class TrialTracker:
    """One supervisory-control trial -> one SCHEMA.md Section 4 row."""

    LIMIT_HOLD = {"wheel_current": 0.20, "hoist_current": 0.20}

    def __init__(self, sim: "VisorSim", operator_id: str):
        self.t0 = sim.time
        self.wall0 = datetime.now()
        self.operator_id = operator_id
        self.scenario = sim.scenario
        self.mode = "VISOR" if sim.visor_on else "BASELINE"
        self.delay_mode = sim.delay_mode
        self.rtt_ms = int(round(sim.fleet.latency_s * 1000.0))
        self.elapsed = 0.0
        self.idle = 0.0
        self.boundary = EdgeCounter()
        self.limits = EdgeCounter()

    def update(self, sim: "VisorSim", dt: float) -> None:
        self.elapsed += dt
        if sim.is_idle():
            self.idle += dt
        self.boundary.update(sim.boundary_flags, dt, {})
        self.limits.update(sim.limit_flags, dt, self.LIMIT_HOLD)

    def row(self) -> Dict[str, object]:
        tid = (
            f"{self.wall0.strftime('%Y%m%d-%H%M%S')}-{self.scenario}-"
            f"{self.mode.lower()}-{self.delay_mode.lower()}"
        )
        pct = 100.0 * self.idle / self.elapsed if self.elapsed > 0 else 0.0
        return {
            "trial_id": tid,
            "operator_id": self.operator_id,
            "scenario": self.scenario,
            "mode": self.mode,
            "rtt_ms": self.rtt_ms,
            "completion_time_s": f"{self.elapsed:.2f}",
            "idle_wait_pct": f"{pct:.2f}",
            "boundary_breaches": self.boundary.count,
            "limit_breaches": self.limits.count,
            "nasa_tlx": "",
        }


def append_trial_row(row: Dict[str, object], path: Path = TRIALS_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with path.open("r", newline="") as fh:
            header = next(csv.reader(fh), [])
        if header != TRIAL_COLUMNS:
            path = path.with_name(f"trials_{datetime.now().strftime('%Y%m%d-%H%M%S')}.csv")
            print(f"[VISOR] trials.csv header mismatch -> writing {path.name}")
    new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TRIAL_COLUMNS)
        if new:
            w.writeheader()
        w.writerow(row)
    return path


class RolloutRecorder:
    """10 Hz SCHEMA.md telemetry CSV writer (data/rollouts/<scenario>_<ts>.csv)."""

    def __init__(self, scenario: str):
        ROLLOUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = ROLLOUT_DIR / f"{scenario}_{ts}.csv"
        k = 1
        while self.path.exists():
            self.path = ROLLOUT_DIR / f"{scenario}_{ts}_{k}.csv"
            k += 1
        self.fh = self.path.open("w", newline="")
        self.writer = csv.writer(self.fh)
        self.writer.writerow(ROLLOUT_COLUMNS)
        self.rows = 0

    def write(self, row: Dict[str, float]) -> None:
        self.writer.writerow([_fmt(row.get(c, 0.0)) for c in ROLLOUT_COLUMNS])
        self.rows += 1
        if self.rows % 50 == 0:
            self.fh.flush()

    def close(self) -> None:
        if not self.fh.closed:
            self.fh.close()


def _fmt(v: float) -> str:
    return f"{float(v):.6g}"


def parse_schema_columns(path: Path = SCHEMA_PATH) -> Tuple[List[str], List[str]]:
    """Extract rollout (Sec 2.1-2.3) and trial (Sec 4) columns from SCHEMA.md."""
    text = path.read_text(encoding="utf-8")
    rollout: List[str] = []
    in_sec2 = False
    for line in text.splitlines():
        if line.startswith("### 2."):
            in_sec2 = True
            continue
        if line.startswith("## ") and not line.startswith("## 2."):
            in_sec2 = False
        if in_sec2 and line.startswith("| `"):
            first = line.split("|")[1]
            rollout.extend(re.findall(r"`([A-Za-z0-9_]+)`", first))
    m = re.search(r"`(trial_id(?:,[a-z_]+)+)`", text)
    trial = m.group(1).split(",") if m else []
    return rollout, trial


# ---------------------------------------------------------------------------
# Simulation core (headless-capable; no OpenGL)
# ---------------------------------------------------------------------------

@dataclass
class SimSettings:
    scenario: str = "wander"
    seed: int = 42
    latency_s: float = LATENCY_DEFAULT
    visor_on: bool = True
    delay_mode: str = "PREVIEW"  # PREVIEW | SIM
    auto_demo: bool = False
    operator_id: str = "op01"
    checkpoint: Optional[str] = None
    bridge: str = "none"            # none | ros2 | stp
    bridge_endpoint: Optional[str] = None
    texture: bool = True            # procedural regolith albedo (skip for pure-physics runs)


class VisorSim:
    """MjModel/MjData + controllers + metrics for one scenario instance."""

    def __init__(self, settings: SimSettings):
        self.settings = settings
        self.scenario = settings.scenario
        rng = np.random.default_rng(settings.seed)
        if self.scenario == "wander":
            world = build_wander_world(rng)
        elif self.scenario == "trailer":
            world = build_trailer_world(rng)
        elif self.scenario == "crane":
            world = build_crane_world(rng)
        else:
            raise ValueError(f"unknown scenario {self.scenario!r}")
        self.world = world
        self.model = mujoco.MjModel.from_xml_string(world.xml)
        if world.elevation is None:  # wander: original RNG order (rocks -> terrain)
            world.elevation = generate_heightfield(HFIELD_NROW, HFIELD_NCOL, rng)
        adr = self.model.hfield_adr[0]
        n = HFIELD_NROW * HFIELD_NCOL
        self.model.hfield_data[adr : adr + n] = world.elevation.reshape(-1)
        self.terrain = TerrainMap(world.elevation)
        self.tex_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_TEXTURE, "regolith")
        if settings.texture and self.tex_id >= 0:
            tex = generate_regolith_texture(world.elevation, settings.seed)
            ta = int(self.model.tex_adr[self.tex_id])
            self.model.tex_data[ta : ta + tex.size] = tex.reshape(-1)
        self.data = mujoco.MjData(self.model)

        variants = {"wander": ["std"] * 3, "trailer": ["tractor"], "crane": ["carrier"]}[self.scenario]
        self.fleet = FleetController(world.n_rovers, rng, variants)
        self.fleet.set_latency(settings.latency_s)
        self.fleet.bind(self.model)
        self._settle_static_geometry()
        self._place_rovers()

        self.trailer = TrailerRig(self.model) if self.scenario == "trailer" else None
        self.crane = CraneRig(self.model) if self.scenario == "crane" else None
        if self.crane is not None:
            self.crane.initialize(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self._settle_prestep()

        self.visor_on = settings.visor_on
        self.delay_mode = settings.delay_mode
        self.delay = CommandDelayBuffer()
        self.applied = OperatorInput()
        self.last_op = OperatorInput()
        self.demo_active = settings.auto_demo and self.scenario in ("trailer", "crane")
        self.demo_t0 = 0.0
        self.demo_phase = ""
        self.demo_vw: Optional[Tuple[float, float]] = None
        self.demo_state = DemoState()
        self.rays_on = True
        self.renderer_view = "fwd"
        self.overlay_ms = 0.0
        self.pendulum_ms = 0.0
        self.bridge = make_bridge(settings.bridge, settings.bridge_endpoint, settings.seed)
        self.bridge_cmd: Optional[OperatorInput] = None
        default_mode = "AUTO" if self.scenario == "wander" else ("DEMO" if self.demo_active else "HOLD")
        for r in self.fleet.rovers:
            r.cmd.mode = default_mode

        self.motors = [MaxonECi52(gear=50.0, eta=0.80) for _ in self.fleet.rovers]
        self.wheel_torque = [0.0] * len(self.fleet.rovers)
        self.ray_cache: dict = {}
        self.overlay: Dict[str, object] = {}
        self.frame = 0
        self.trial: Optional[TrialTracker] = None
        self.recorder: Optional[RolloutRecorder] = None
        self.last_trial_path: Optional[Path] = None
        self.boundary_flags: Dict[str, bool] = {}
        self.limit_flags: Dict[str, bool] = {}
        # IMU starts from the settled specific force (+1.62 m/s^2 up at rest).
        sd = self.data.sensordata
        self.imu = {
            r.index: np.concatenate([sd[r.acc_adr : r.acc_adr + 3], sd[r.gyro_adr : r.gyro_adr + 3]]).copy()
            for r in self.fleet.rovers
        }
        self.telemetry_window: Deque[List[float]] = collections.deque(maxlen=WINDOW_STEPS)
        self.forecaster = Forecaster(settings.checkpoint)
        self.rock_info = self._collect_rocks()
        self.fleet.sense(self.model, self.data, self.ray_cache)
        if self.trailer is not None:
            self.trailer.measure(self.model, self.data)
        if self.crane is not None:
            self.crane.measure(self.model, self.data)
        self.compute_overlays()

    # --- setup helpers -----------------------------------------------------

    def _settle_prestep(self) -> None:
        """
        Silent ~0.4 s pre-roll with zero drive commands so every wheel, trailer
        wheel and payload is in contact before logging starts; then t := 0.
        """
        m, d = self.model, self.data
        d.ctrl[:] = 0.0
        if self.crane is not None:
            c = self.crane
            d.ctrl[c.a_yaw], d.ctrl[c.a_pitch], d.ctrl[c.a_hoist] = c.yaw_target, c.pitch_target, c.cable
        for _ in range(int(round(SETTLE_S / PHYS_DT))):
            mujoco.mj_step(m, d)
        for r in self.fleet.rovers:  # bleed residual settling velocity
            d.qvel[r.qvel_adr : r.qvel_adr + 6] *= 0.0
        d.time = 0.0
        mujoco.mj_forward(m, d)
        mujoco.mj_rnePostConstraint(m, d)
        mujoco.mj_sensorAcc(m, d)
        if self.crane is not None:
            self.crane.cable = max(float(d.ten_length[self.crane.tendon]), CABLE_RANGE[0])

    def _settle_static_geometry(self) -> None:
        """Rest static rocks / pad markers on the actual heightfield surface."""
        m = self.model
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if name.startswith("rock_"):
                g = m.body_geomadr[b]
                sx, sy, hz = (float(v) for v in m.geom_size[g][:3])
                x, y = m.body_pos[b][0], m.body_pos[b][1]
                # Grounded on the lowest point under the footprint (never floating)
                # and embedded ~35 % into the regolith.
                h = min(self.terrain.height(x + dx, y + dy)
                        for dx in (-0.7 * sx, 0.0, 0.7 * sx) for dy in (-0.7 * sy, 0.0, 0.7 * sy))
                m.body_pos[b][2] = h + 0.65 * hz
        if self.scenario == "wander":
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "landing_pad")
            hs = [
                self.terrain.height(PAD_CENTER[0] + dx, PAD_CENTER[1] + dy)
                for dx in np.linspace(-PAD_HALF * 0.6, PAD_HALF * 0.6, 5)
                for dy in np.linspace(-PAD_HALF * 0.6, PAD_HALF * 0.6, 5)
            ]
            m.geom_pos[gid][2] = float(np.median(hs)) + 0.02

    def _place_rovers(self) -> None:
        """Spawn each chassis just above the local terrain (no buried wheels)."""
        for rover in self.fleet.rovers:
            q = rover.qpos_adr
            x, y = float(self.data.qpos[q]), float(self.data.qpos[q + 1])
            qw, qx, qy, qz = self.data.qpos[q + 3 : q + 7]
            yaw = math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
            pts = [(wx, wy) for wx in (-0.55, 0.0, 0.55) for wy in (-HALF_TRACK, HALF_TRACK)]
            if rover.variant == "tractor":
                cx = HITCH_X - TRAILER_L
                pts += [(cx + ax, wy) for ax in (0.27, -0.27) for wy in (-0.63, 0.63)]
            c, s = math.cos(yaw), math.sin(yaw)
            hmax = max(self.terrain.height(x + c * px - s * py, y + s * px + c * py) for px, py in pts)
            # Exact wheel-bottom contact (chassis -> wheel center 0.22 m, radius 0.16 m).
            self.data.qpos[q + 2] = hmax - WHEEL_Z + WHEEL_R + 0.002

    def _collect_rocks(self) -> List[Tuple[int, float]]:
        out = []
        m = self.model
        for b in range(m.nbody):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or ""
            if name.startswith("rock_"):
                g = m.body_geomadr[b]
                out.append((b, float(max(m.geom_size[g][0], m.geom_size[g][1]))))
        return out

    # --- properties --------------------------------------------------------

    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def selected(self) -> RoverState:
        return self.fleet.rovers[self.fleet.selected]

    # --- UI actions --------------------------------------------------------

    def toggle_visor(self) -> None:
        self.visor_on = not self.visor_on

    def toggle_delay(self) -> None:
        self.delay_mode = "SIM" if self.delay_mode == "PREVIEW" else "PREVIEW"
        self.delay.clear()

    def brake(self) -> None:
        self.demo_active = False
        self.fleet.brake("AUTO" if self.scenario == "wander" else "HOLD")
        if self.crane is not None:
            self.crane.set_command(0.0, 0.0, 0.0)

    def start_trial(self) -> None:
        self.trial = TrialTracker(self, self.settings.operator_id)

    def stop_trial(self) -> Optional[Dict[str, object]]:
        if self.trial is None:
            return None
        row = self.trial.row()
        self.last_trial_path = append_trial_row(row)
        self.trial = None
        print(f"[VISOR] trial logged -> {self.last_trial_path}: {row}")
        return row

    def toggle_trial(self) -> None:
        if self.trial is None:
            self.start_trial()
        else:
            self.stop_trial()

    def start_recording(self) -> None:
        if self.recorder is None:
            self.recorder = RolloutRecorder(self.scenario)
            print(f"[VISOR] recording 10 Hz rollout -> {self.recorder.path}")

    def stop_recording(self) -> None:
        if self.recorder is not None:
            self.recorder.close()
            print(f"[VISOR] rollout closed: {self.recorder.path} ({self.recorder.rows} rows)")
            self.recorder = None

    def toggle_recording(self) -> None:
        if self.recorder is None:
            self.start_recording()
        else:
            self.stop_recording()

    def close(self) -> None:
        if self.trial is not None:
            self.stop_trial()
        self.stop_recording()
        try:
            self.bridge.close()
        except Exception:  # pragma: no cover
            pass

    # --- stepping ----------------------------------------------------------

    def step_frame(self, op: OperatorInput) -> None:
        """One 20 ms control tick: delay buffer -> controllers -> 10 physics steps."""
        t = self.time
        ext = self._poll_bridge()
        if ext is not None and not op.any_active:
            op = ext  # external (ROS 2 / STP) supervisory command
        self.last_op = op
        if op.any_active and self.demo_active:
            self.demo_active = False  # operator takes over
            for r in self.fleet.rovers:
                if r.cmd.mode == "DEMO":
                    r.cmd.mode = "HOLD"
        if self.delay_mode == "SIM":
            self.delay.push(t, op)
            self.applied = self.delay.output(t, self.fleet.latency_s)
        else:
            self.applied = op

        self.demo_vw = None
        crane_cmd = (self.applied.slew, self.applied.luff, self.applied.hoist)
        if self.demo_active:
            td = t - self.demo_t0
            if self.trailer is not None:
                v, w, self.demo_phase = trailer_demo_command(td, self.selected, self.trailer, self.demo_state)
                self.demo_vw = (v, w)
            if self.crane is not None:
                s, l, h, self.demo_phase, action = crane_demo_command(td, self.crane, self.demo_state)
                crane_cmd = (s, l, h)
                if action == "release":
                    self.crane.set_latch(False, t)

        self.fleet.update(self.model, self.data, self.ray_cache, self.applied, self.demo_vw)
        self.fleet.write_controls(self.data)
        if self.crane is not None:
            self.crane.set_command(*crane_cmd)
            self.crane.pre_frame(self.data)

        imu_acc = {r.index: np.zeros(6) for r in self.fleet.rovers}
        for _ in range(SUBSTEPS):
            if self.crane is not None:
                self.crane.pre_substep(self.data)
            mujoco.mj_step(self.model, self.data)
            if self.crane is not None:
                self.crane.post_substep(self.data)
            sd = self.data.sensordata
            for r in self.fleet.rovers:
                imu_acc[r.index][:3] += sd[r.acc_adr : r.acc_adr + 3]
                imu_acc[r.index][3:] += sd[r.gyro_adr : r.gyro_adr + 3]
        for r in self.fleet.rovers:
            self.imu[r.index] = 0.5 * self.imu[r.index] + 0.5 * (imu_acc[r.index] / SUBSTEPS)

        self._post_frame()

    def _post_frame(self) -> None:
        d = self.data
        for k, r in enumerate(self.fleet.rovers):
            tau = max(abs(float(d.actuator_force[a])) for a in r.act_ids)
            self.wheel_torque[k] = tau
            self.motors[k].step(tau, FRAME_DT)
        self.fleet.sense(self.model, self.data, self.ray_cache)
        if self.trailer is not None:
            self.trailer.measure(self.model, d, self.selected.speed)
        if self.crane is not None:
            self.crane.measure(self.model, d, self.time)
        self._update_flags()
        if self.trial is not None:
            self.trial.update(self, FRAME_DT)
        self.frame += 1
        t0 = time.perf_counter()
        self.compute_overlays()
        self.overlay_ms = 1000.0 * (time.perf_counter() - t0)
        if self.frame % FRAMES_PER_SAMPLE == 0:
            row = self.telemetry_row()
            self.telemetry_window.append([row[c] for c in CORE_COLUMNS])
            if self.recorder is not None:
                self.recorder.write(row)
            try:
                self.bridge.publish_telemetry(row, self.time)
                self.bridge.publish_overlay_summary(self.overlay_summary(), self.time)
            except Exception as exc:  # pragma: no cover - never let a bridge kill the sim
                print(f"[VISOR] bridge error ({exc}); falling back to --bridge none")
                self.bridge = make_bridge("none")

    # --- bridge / toggles ---------------------------------------------------

    def _poll_bridge(self) -> Optional[OperatorInput]:
        try:
            cmds = self.bridge.poll_commands(self.time)
        except Exception:  # pragma: no cover
            cmds = []
        for cmd in cmds:
            kind = cmd.get("type")
            if kind == "cmd_vel":
                self.bridge_cmd = OperatorInput(drive_active=True, v=float(cmd.get("v", 0.0)),
                                                w=float(cmd.get("w", 0.0)))
            elif kind == "crane_cmd":
                self.bridge_cmd = OperatorInput(slew=float(cmd.get("slew", 0.0)), luff=float(cmd.get("luff", 0.0)),
                                                hoist=float(cmd.get("hoist", 0.0)))
                if "latch" in cmd and self.crane is not None:
                    self.crane.set_latch(bool(cmd["latch"]), self.time)
            elif kind == "stop":
                self.bridge_cmd = None
        return self.bridge_cmd

    def toggle_rays(self) -> None:
        self.rays_on = not self.rays_on

    def toggle_latch(self) -> bool:
        if self.crane is None:
            return False
        return self.crane.set_latch(not self.crane.latched, self.time)

    def overlay_summary(self) -> Dict[str, object]:
        """Compact, JSON-safe digest of the VISOR affordance state (bridges / logs)."""
        ov = self.overlay
        out: Dict[str, object] = {
            "t": round(self.time, 3), "scenario": self.scenario,
            "mode": "VISOR" if self.visor_on else "BASELINE",
            "rtt_ms": int(round(self.fleet.latency_s * 1000)), "delay_mode": self.delay_mode,
            "uncertainty_m": round(float(ov.get("unc_margin", 0.0)), 3),
        }
        if "dock" in ov:
            dk = ov["dock"]
            out.update(pred_lat_err=round(dk["pred_lat_err"], 3),
                       pred_yaw_err_deg=round(math.degrees(dk["pred_yaw_err"]), 2),
                       dock_status=["green", "amber", "red"][int(dk["status"])],
                       hitch_deg=round(math.degrees(self.trailer.psi), 2), docked=bool(self.trailer.docked))
        if "crane" in ov:
            cf = ov["crane"]
            out.update(sway_deg=round(math.degrees(math.hypot(*self.crane.sway)), 2),
                       sway_env_deg=round(math.degrees(cf["theta_env"]), 2),
                       bed_fit=["green", "amber", "red"][int(cf["status"])],
                       tension_ratio=round(cf["tension_ratio"], 3), hook_latched=bool(self.crane.latched))
        return out

    # --- metrics -----------------------------------------------------------

    def is_idle(self) -> bool:
        idle = self.selected.speed < IDLE_SPEED
        if self.crane is not None:
            idle = idle and self.crane.idle
        return idle

    def _rock_breach(self, xy: np.ndarray) -> bool:
        for b, rad in self.rock_info:
            if math.hypot(xy[0] - self.data.xpos[b][0], xy[1] - self.data.xpos[b][1]) < rad + ROCK_KEEPOUT_MARGIN:
                return True
        return False

    def _berm_breach(self, xy: np.ndarray) -> bool:
        for (x0, y0, x1, y1) in self.world.berms:
            d = float(_segment_distance(np.array(xy[0]), np.array(xy[1]), x0, y0, x1, y1))
            if d < BERM_KEEPOUT:
                return True
        return False

    def _update_flags(self) -> None:
        sel = self.selected
        b = {"rock_keepout": self._rock_breach(sel.pos)}
        if self.trailer is not None:
            tr = self.trailer
            b["trailer_rock"] = self._rock_breach(tr.center)
            b["berm"] = self._berm_breach(sel.pos) or self._berm_breach(tr.center)
            b["jackknife"] = abs(math.degrees(tr.psi)) > HITCH_RED_DEG
        if self.crane is not None:
            b["payload_impact"] = self.crane.payload_contact_other
        k = self.fleet.selected
        lim = {
            "wheel_current": self.motors[k].current > MaxonECi52.I_MAX_CONT,
            "wheel_temp": self.motors[k].temp > MaxonECi52.T_LIMIT,
        }
        if self.crane is not None:
            lim["hoist_tension"] = self.crane.tension > HOIST_TENSION_LIMIT
            lim["hoist_current"] = self.crane.hoist_motor.current > MaxonECi52.I_MAX_CONT
            lim["hoist_temp"] = self.crane.hoist_motor.temp > MaxonECi52.T_LIMIT
        self.boundary_flags = b
        self.limit_flags = lim

    def telemetry_row(self) -> Dict[str, float]:
        """One SCHEMA.md Section 2 row for the selected rover (+ scenario rigs)."""
        d = self.data
        r = self.selected
        k = self.fleet.selected
        q = r.qpos_adr
        dv = r.qvel_adr
        roll, pitch, yaw = euler_zyx(r.mat)
        v_world = d.qvel[dv : dv + 3]
        v_body = r.mat.T @ v_world
        w_world = r.mat @ d.qvel[dv + 3 : dv + 6]
        u_v, u_w = wheels_to_vw(r.cmd.left, r.cmd.right)
        wheel_w = float(np.mean([d.qvel[j] for j in r.wheel_dofs]))
        v_wheel = WHEEL_R * wheel_w
        t_pitch, t_roll = self.terrain.slope(r.pos[0], r.pos[1], yaw)
        imu = self.imu[r.index]
        row: Dict[str, float] = {
            "timestamp": round(self.time, 6),
            "rtt_ms": round(self.fleet.latency_s * 1000.0, 3),
            "x": d.qpos[q], "y": d.qpos[q + 1], "z": d.qpos[q + 2],
            "roll": roll, "pitch": pitch, "yaw": yaw,
            "vx": v_body[0], "vy": v_body[1], "wz": w_world[2],
            "u_v_cmd": u_v, "u_w_cmd": u_w,
            "track_err_v": u_v - v_body[0],
            "imu_ax": imu[0], "imu_ay": imu[1], "imu_az": imu[2],
            "imu_wx": imu[3], "imu_wy": imu[4], "imu_wz": imu[5],
            "terrain_pitch": t_pitch, "terrain_roll": t_roll,
            "wheel_slip": (v_wheel - v_body[0]) / max(abs(v_wheel), 0.05),
            "wheel_torque": self.motors[k].torque,
            "motor_current": self.motors[k].current,
            "motor_temp": self.motors[k].temp,
        }
        for c in TRAILER_COLUMNS + CRANE_COLUMNS:
            row[c] = 0.0
        if self.trailer is not None:
            tr = self.trailer
            row.update(hitch_angle=tr.psi, trailer_x=tr.center[0], trailer_y=tr.center[1], trailer_yaw=tr.yaw)
        if self.crane is not None:
            c = self.crane
            row.update(
                boom_yaw=c.boom_yaw, boom_pitch=c.boom_pitch, cable_length=c.cable,
                payload_x=c.payload_pos[0], payload_y=c.payload_pos[1], payload_z=c.payload_pos[2],
                sway_x=c.sway[0], sway_y=c.sway[1], sway_vx=c.sway_dot[0], sway_vy=c.sway_dot[1],
                hoist_tension=c.tension, hoist_current=c.hoist_motor.current,
                hoist_temp=c.hoist_motor.temp,
            )
        return row

    # --- predictive overlays (computed once per frame) ----------------------

    def horizon_s(self) -> float:
        return max(TRAJ_HORIZON_S, self.fleet.latency_s + 1.0)

    def _vw_schedule(self, rover: RoverState, n: int) -> Tuple[np.ndarray, np.ndarray]:
        if (
            rover.index == self.fleet.selected
            and rover.cmd.mode == "MANUAL"
            and self.delay_mode == "SIM"
        ):
            sched = self.delay.schedule(self.time, self.fleet.latency_s, n, TRAJ_DT)
            v = np.array([o.v if o.drive_active else 0.0 for o in sched])
            w = np.array([o.w if o.drive_active else 0.0 for o in sched])
            return v, w
        v, w = wheels_to_vw(rover.cmd.left, rover.cmd.right)
        if abs(v) < 0.05 and rover.speed > 0.05:
            v = rover.v_body
        return np.full(n, v), np.full(n, w)

    def compute_overlays(self) -> None:
        lat = self.fleet.latency_s
        horizon = self.horizon_s()
        n = max(2, int(round(horizon / TRAJ_DT)))
        idx_lat = min(n - 1, max(0, int(round(lat / TRAJ_DT)) - 1))
        # Outer uncertainty boundary grows strictly with latency (+ learned radius).
        unc = 0.10 + 0.12 * lat
        ov: Dict[str, object] = {"rovers": {}, "n": n, "idx_lat": idx_lat}
        for rover in self.fleet.rovers:
            v_seq, w_seq = self._vw_schedule(rover, n)
            half_w = 0.55 + 0.12 * abs(float(v_seq[0]))
            center, yaws, widths = predict_trajectory_kinematic(
                rover.pos, rover.yaw, v_seq, w_seq, half_w
            )
            if rover.index == self.fleet.selected:
                learned = self.forecaster.rover_path(np.asarray(self.telemetry_window), horizon)
                if learned is not None and len(learned[0]) >= 2:
                    center, widths = learned[0], learned[1]
                    unc = max(unc, float(np.mean(widths[: idx_lat + 1])))
            if lat <= 1e-6:
                gpos, gyaw = rover.pos.copy(), rover.yaw
            else:
                gpos, gyaw = center[idx_lat].copy(), float(yaws[idx_lat])
            gpos[2] = self.terrain.height(gpos[0], gpos[1]) - WHEEL_Z + WHEEL_R
            ov["rovers"][rover.index] = {
                "center": center, "yaws": yaws, "widths": widths, "ghost": (gpos, gyaw),
                "v": float(v_seq[0]), "w": float(w_seq[0]),
            }
            if rover.variant == "tractor" and self.trailer is not None:
                tp = predict_trailer_kinematic(rover.pos, rover.yaw, self.trailer.psi, v_seq, w_seq)
                ov["trailer"] = tp
                ov["dock"] = predict_docking_alignment(tp, float(v_seq[0]), self.world.berms, idx_lat)
        ov["unc_margin"] = unc
        if self.crane is not None:
            t0 = time.perf_counter()
            ov["crane"] = self._crane_forecast(lat, horizon)
            self.pendulum_ms = 1000.0 * (time.perf_counter() - t0)
        self.overlay = ov

    def _boom_tip_plan(self, taus: np.ndarray) -> np.ndarray:
        """Boom-tip world positions along the commanded slew / luff (servo lag 0.22 s)."""
        c = self.crane
        lander = self.data.xpos[c.lander]
        lag = np.exp(-taus / 0.22)
        yaw = np.clip(c.yaw_target + c.cmd_slew * taus, *BOOM_YAW_RANGE) + (c.boom_yaw - c.yaw_target) * lag
        pitch = np.clip(c.pitch_target + c.cmd_luff * taus, *BOOM_PITCH_RANGE) + (c.boom_pitch - c.pitch_target) * lag
        cp, sp = np.cos(pitch), np.sin(pitch)
        rx = BOOM_LEN * cp + BOOM_TIP_DROP * sp
        rz = BOOM_LEN * sp - BOOM_TIP_DROP * cp
        return np.column_stack([
            lander[0] + np.cos(yaw) * rx,
            lander[1] + np.sin(yaw) * rx,
            lander[2] + CRANE_TURRET_Z + CRANE_BOOM_Z + rz,
        ])

    def _crane_forecast(self, lat: float, horizon: float) -> Dict[str, object]:
        c = self.crane
        n = max(2, int(round(horizon / TRAJ_DT)))
        k_lat = min(n - 1, max(0, int(round(lat / TRAJ_DT)) - 1))
        taus_half = np.arange(2 * n + 1) * (0.5 * TRAJ_DT)
        pivots = self._boom_tip_plan(taus_half)
        L_eff = c.L_eff
        off = L_eff - c.cable                     # hook eye -> combined COM
        r_len = max(float(np.linalg.norm(c.r_rel)), 0.3)
        resting = c.payload_on_bed or c.payload_on_stage or c.tension < 5.0 or not c.latched
        if resting:
            centers = np.repeat(c.payload_pos[None, :], n, axis=0)
            sway_pred = np.zeros((n, 2))
            axes = np.repeat((c.tip - c.payload_pos)[None, :], n, axis=0)
        else:
            u0 = c.r_rel / r_len
            L_dot = c.hoist_rate if c.latched else 0.0
            pr = predict_pendulum(u0 * L_eff, c.v_rel * (L_eff / r_len), L_eff, L_dot, pivots,
                                  TRAJ_DT, (CABLE_RANGE[0] + off, CABLE_RANGE[1] + off))
            u = pr["r"] / np.maximum(np.linalg.norm(pr["r"], axis=1, keepdims=True), 1e-9)
            # module COM sits slightly below the combined (module + rig) COM
            seg = (pr["L"] + HOOK_ABOVE_COM * HOOK_MASS / (PAYLOAD_MASS + HOOK_MASS))[:, None]
            centers = pivots[2::2][:n] + u * seg
            sway_pred = pr["sway"]
            axes = -u
        ghost_center = c.payload_pos.copy() if lat <= 1e-6 else centers[k_lat].copy()
        ghost_axis = (c.tip - c.payload_pos) if lat <= 1e-6 else axes[k_lat]
        sway_now = math.hypot(*c.sway) if not resting else 0.0
        sway_mag = np.hypot(sway_pred[:, 0], sway_pred[:, 1])
        sway_commit = float(np.max(sway_mag[: k_lat + 1])) if len(sway_mag) else 0.0
        theta_env = min(math.radians(35.0),
                        max(sway_now, sway_commit) * (1.0 + 0.10 * lat) + math.radians(0.6) * lat + math.radians(1.0))

        # Drop-zone reticle: predicted payload footprint on the carrier bed.
        bed = c.bed_geom
        bed_c = self.data.geom_xpos[bed].copy()
        bed_m = self.data.geom_xmat[bed].reshape(3, 3).copy()
        bed_top = bed_c + bed_m[:, 2] * CARRIER_BED[2]
        local = bed_m.T @ (ghost_center - bed_c)
        hx, hy = CARRIER_BED[0], CARRIER_BED[1]
        if abs(local[0]) <= CHOCK_SAFE[0] and abs(local[1]) <= CHOCK_SAFE[1]:
            status = 0.0
        elif abs(local[0]) <= hx - 0.5 * PAYLOAD_R and abs(local[1]) <= hy - 0.5 * PAYLOAD_R:
            status = 1.0
        else:
            status = 2.0
        reticle = ghost_center.copy()
        reticle[2] = bed_top[2] + 0.012
        plumb = c.payload_pos.copy()
        plumb[2] = bed_top[2] + 0.014
        dist_bed = float(math.hypot(*(ghost_center[:2] - bed_top[:2])))
        return {
            "centers": centers, "ghost_center": ghost_center, "ghost_axis": ghost_axis,
            "theta_env": theta_env, "L_eff": L_eff, "status": status, "sway_pred": sway_pred,
            "reticle": reticle, "plumb": plumb, "bed_c": bed_top, "bed_m": bed_m, "dist_bed": dist_bed,
            "tension_ratio": c.tension / HOIST_TENSION_LIMIT, "k_lat": k_lat, "resting": resting,
            "sway_level_deg": math.degrees(max(sway_now, sway_commit)),
            "sway_now_deg": math.degrees(sway_now), "sway_commit_deg": math.degrees(sway_commit),
        }

    # --- HUD text ----------------------------------------------------------

    def mode_label(self, r: RoverState) -> str:
        return {"AUTO": "AUTO WANDER", "MANUAL": "MANUAL", "HOLD": "HOLD", "DEMO": "AUTO DEMO"}[r.cmd.mode]

    def status_rows(self) -> List[Tuple[str, str]]:
        sel = self.selected
        k = self.fleet.selected
        lat = self.fleet.latency_s
        delayed = " (cmd delayed)" if self.delay_mode == "SIM" and sel.cmd.mode == "MANUAL" else ""
        who = "Carrier" if self.scenario == "crane" else f"Rover {sel.index + 1}"
        rows = [
            ("VISOR | Lunar South Pole", f"Scenario {SCENARIO_TITLES[self.scenario]}"),
            ("Selected", f"{who}  {self.mode_label(sel)}{delayed}"),
            ("Speed / Min range", f"{sel.speed:.2f} m/s   {sel.min_range:.2f} m"),
            ("RTT latency / Delay", f"{lat:.2f} s   {self.delay_mode}"),
        ]
        if self.scenario == "wander":
            n_auto = sum(r.cmd.mode == "AUTO" for r in self.fleet.rovers)
            rows.append(("Fleet", f"{n_auto} auto  {len(self.fleet.rovers) - n_auto} manual/hold"))
        if self.trailer is not None:
            deg = math.degrees(self.trailer.psi)
            state = ("OK" if abs(deg) < HITCH_GAUGE_AMBER else
                     ("CAUTION" if abs(deg) < HITCH_GAUGE_RED else "JACKKNIFE RISK"))
            rows.append(("Hitch angle", f"{deg:+6.1f} deg  {state}"))
            tr = self.trailer
            rows.append(("Dock gap / lat / yaw",
                         f"{max(tr.dock_gap, 0.0):.2f} m  {tr.dock_lat:+.2f} m  {math.degrees(tr.dock_yaw):+.1f} deg"))
            dk = self.overlay.get("dock")
            if tr.docked:
                rows.append(("Docking gate", "DOCKED - LATCH OK"))
            elif dk is not None:
                st = ["GREEN", "AMBER (correct)", "RED (risk)"][int(dk["status"])]
                rows.append(("Docking gate pred",
                             f"{dk['pred_lat_err']:+.2f} m  {math.degrees(dk['pred_yaw_err']):+.1f} deg  {st}"))
        if self.crane is not None:
            c = self.crane
            sway = math.degrees(math.hypot(*c.sway))
            rows.append(("Boom slew / luff", f"{math.degrees(c.boom_yaw):+.1f} / {math.degrees(c.boom_pitch):.1f} deg"))
            rows.append(("Cable / Sway", f"{c.cable:.2f} m   {sway:.1f} deg"))
            rows.append(("Hoist tension / I", f"{c.tension:5.1f} N   {c.hoist_motor.current:.2f} A"))
            cf = self.overlay.get("crane")
            fit = ["GREEN", "AMBER", "RED"][int(cf["status"])] if cf else "-"
            hook = "LATCHED" if c.latched else "RELEASED"
            if c.payload_on_bed:
                fit = "ON BED"
            rows.append(("Hook (E) / Bed fit", f"{hook}   {fit}"))
        m = self.motors[k]
        rows.append(("Drive motor I / T", f"{m.current:.2f} A   {m.temp:.1f} C"))
        if self.demo_active:
            rows.append(("Auto demo", self.demo_phase))
        if self.trial is not None:
            tr_ = self.trial
            rows.append(("Trial", f"TRIAL: REC {tr_.elapsed:.1f}s  B{tr_.boundary.count} L{tr_.limits.count}"))
        else:
            rows.append(("Trial", "idle"))
        if self.recorder is not None:
            rows.append(("Rollout CSV", f"REC {self.recorder.rows} rows @10Hz"))
        return rows


# ---------------------------------------------------------------------------
# Visualization helpers (mjvGeom overlays)
# ---------------------------------------------------------------------------

def _add_geom(scn, gtype, size, pos, mat, rgba) -> Optional[mujoco.MjvGeom]:
    if scn.ngeom >= scn.maxgeom:
        return None
    scn.ngeom += 1
    geom = scn.geoms[scn.ngeom - 1]
    mujoco.mjv_initGeom(
        geom, gtype,
        np.asarray(size, dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(mat, dtype=np.float64).reshape(9),
        np.asarray(rgba, dtype=np.float32),
    )
    geom.castshadow = 0  # affordances must never shade the real scene
    return geom


_ZERO3 = np.zeros(3)
_ZERO9 = np.zeros(9)
_EYE9 = np.eye(3).reshape(9)


def _add_capsule(scn, p1, p2, radius, rgba) -> None:
    geom = _add_geom(scn, mujoco.mjtGeom.mjGEOM_CAPSULE, _ZERO3, _ZERO3, _ZERO9, rgba)
    if geom is not None:
        mujoco.mjv_connector(
            geom, mujoco.mjtGeom.mjGEOM_CAPSULE, radius,
            np.asarray(p1, dtype=np.float64), np.asarray(p2, dtype=np.float64),
        )


def _add_sphere(scn, center, radius, rgba) -> None:
    _add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, (radius, 0, 0), center, _EYE9, rgba)


def _add_box(scn, center, size, mat3, rgba) -> None:
    _add_geom(scn, mujoco.mjtGeom.mjGEOM_BOX, size, center, mat3, rgba)


def _add_cylinder(scn, center, radius, half_h, mat3, rgba) -> None:
    _add_geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, (radius, half_h, 0), center, mat3, rgba)


def _add_line(scn, p1, p2, width_px, rgba) -> None:
    """Crisp screen-space line (width in pixels) - used for thin edge outlines."""
    geom = _add_geom(scn, mujoco.mjtGeom.mjGEOM_LINE, _ZERO3, _ZERO3, _ZERO9, rgba)
    if geom is not None:
        mujoco.mjv_connector(
            geom, mujoco.mjtGeom.mjGEOM_LINE, width_px,
            np.asarray(p1, dtype=np.float64), np.asarray(p2, dtype=np.float64),
        )


def _add_label(scn, pos, text: str, rgba=(1, 1, 1, 0)) -> None:
    """Invisible anchor carrying a 3D text label (MuJoCo renders geom labels)."""
    geom = _add_geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, (0.001, 0, 0), pos, _EYE9, rgba)
    if geom is not None:
        geom.label = text[:99]


def _dashed(scn, pts, radius, rgba, on: int = 1, off: int = 1, line_px: float = 0.0) -> None:
    """Dashed polyline through ``pts`` (capsules, or pixel lines if line_px > 0)."""
    period = on + off
    for i in range(len(pts) - 1):
        if i % period < on:
            if line_px > 0:
                _add_line(scn, pts[i], pts[i + 1], line_px, rgba)
            else:
                _add_capsule(scn, pts[i], pts[i + 1], radius, rgba)


def level_rgba(level: float, alpha: float) -> List[float]:
    """0 -> cyan (nominal), 1 -> amber, 2 -> red (sway / tension style)."""
    cyan = (0.15, 0.88, 1.0, alpha)
    amber = (1.0, 0.70, 0.12, alpha)
    red = (1.0, 0.18, 0.12, alpha)
    if level <= 1.0:
        return _lerp_rgba(cyan, amber, level)
    return _lerp_rgba(amber, red, level - 1.0)


def sway_level(deg: float) -> float:
    if deg < SWAY_AMBER_DEG:
        return max(0.0, (deg - (SWAY_AMBER_DEG - 2.0)) / 2.0) * 0.5
    if deg < SWAY_RED_DEG:
        return 1.0 + 0.5 * (deg - SWAY_AMBER_DEG) / (SWAY_RED_DEG - SWAY_AMBER_DEG)
    return 2.0


def gauge_level(psi_abs_deg: float) -> float:
    if psi_abs_deg < HITCH_GAUGE_AMBER:
        return 0.0
    if psi_abs_deg < HITCH_GAUGE_RED:
        return 1.0
    return 2.0


class _Drape:
    """Terrain-following z for ground overlays (never cut through berms)."""

    def __init__(self, sim: "VisorSim", dz: float = 0.035):
        self.t = sim.terrain
        self.dz = dz

    def p(self, x: float, y: float, dz: Optional[float] = None) -> np.ndarray:
        return np.array([x, y, self.t.height(x, y) + (self.dz if dz is None else dz)])


# --- footprint-conforming stadium envelopes ---------------------------------

def pill(cx: float, cy: float, yaw: float, half_len: float, radius: float) -> Tuple[float, ...]:
    return (cx, cy, yaw, max(half_len - radius, 0.0), radius)


def _pill_points(p, n_arc: int = 9) -> List[Tuple[float, float]]:
    cx, cy, yaw, a, r = p
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for end, a0 in ((a, -0.5 * math.pi), (-a, 0.5 * math.pi)):
        for i in range(n_arc + 1):
            ang = a0 + math.pi * i / n_arc
            lx, ly = end + r * math.cos(ang), r * math.sin(ang)
            pts.append((cx + c * lx - s * ly, cy + s * lx + c * ly))
    pts.append(pts[0])
    return pts


def _in_pill(x: float, y: float, p, shrink: float = 0.02) -> bool:
    cx, cy, yaw, a, r = p
    c, s = math.cos(yaw), math.sin(yaw)
    lx = c * (x - cx) + s * (y - cy)
    ly = -s * (x - cx) + c * (y - cy)
    lx = max(abs(lx) - a, 0.0)
    return lx * lx + ly * ly < (r - shrink) ** 2


def draw_envelope(scn, drape: _Drape, pills, rgba, width: float = 0.016, dashed: bool = False,
                  n_arc: int = 9) -> None:
    """Union outline of articulated stadium footprints, draped on the regolith."""
    for i, p in enumerate(pills):
        others = [q for j, q in enumerate(pills) if j != i]
        pts = _pill_points(p, n_arc)
        for k in range(len(pts) - 1):
            if dashed and k % 2:
                continue
            (x0, y0), (x1, y1) = pts[k], pts[k + 1]
            if any(_in_pill(x0, y0, q) and _in_pill(x1, y1, q) for q in others):
                continue
            _add_capsule(scn, drape.p(x0, y0), drape.p(x1, y1), width, rgba)


def rover_pill(pos, yaw, margin: float = 0.0):
    return pill(pos[0], pos[1], yaw, 0.92 + margin, 0.72 + margin)


def trailer_pill(center, yaw, margin: float = 0.0):
    return pill(center[0], center[1], yaw, TRAILER_BED[0] + 0.18 + margin, TRAILER_HALF_W + 0.10 + margin)


# --- rangefinders -------------------------------------------------------------

def draw_rangefinder_rays(scn, rays) -> None:
    """Ultra-thin alpha-gradient rays: faint cool teal; only close hits warm up."""
    teal = (0.30, 0.85, 0.88)
    for origin, end, dist, hit in rays:
        warm = 0.0
        if hit and dist < RAY_WARN_DIST:
            warm = 1.0 - dist / RAY_WARN_DIST
        if warm > 0:
            col = _lerp_rgba(teal + (1,), (1.0, 0.70, 0.22, 1), min(1.0, 2.0 * warm))
            if warm > 0.5:
                col = _lerp_rgba(col, (1.0, 0.28, 0.16, 1), 2.0 * (warm - 0.5))
        else:
            col = list(teal) + [1.0]
        seg = RAY_SEGMENTS
        d = end - origin
        for i in range(seg):
            s0, s1 = i / seg, (i + 1) / seg
            frac = (0.5 * (s0 + s1) * dist) / RAY_MAX_DIST
            a = 0.30 - 0.26 * frac
            if warm > 0:
                a = min(0.55, a + 0.18 * warm)
            _add_capsule(scn, origin + d * s0, origin + d * s1, 0.0045 + 0.004 * warm, col[:3] + [a])
        if warm > 0:
            _add_sphere(scn, end, 0.022 + 0.018 * warm, col[:3] + [0.85])


# --- predicted path ribbon + ghosts ---------------------------------------------

def draw_swept_ribbon(scn, drape: _Drape, center, yaws, k_end: int, half_w: float,
                      rgb=(0.20, 0.95, 0.80), a0: float = 0.26, a1: float = 0.08, stride: int = 1) -> None:
    """Graduated translucent swept ribbon t -> t + latency (flat draped quads)."""
    k_end = min(k_end, len(center) - 1)
    pts = [center[0]] + [center[k] for k in range(stride, k_end + 1, stride)]
    if len(pts) < 2:
        return
    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        ln = math.hypot(dx, dy)
        if ln < 1e-4:
            continue
        mid = drape.p(0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1]), 0.03)
        f = i / max(len(pts) - 2, 1)
        _add_box(scn, mid, (0.5 * ln + 0.005, half_w, 0.003), rot_z(math.atan2(dy, dx)),
                 list(rgb) + [a0 + (a1 - a0) * f])


def draw_prediction_arc(scn, drape: _Drape, center, k_lat: int, rgb=(0.20, 0.95, 0.80),
                        selected: bool = True) -> None:
    """Dashed centerline to the ghost (t + latency), faint dots beyond to the horizon."""
    n = len(center)
    pts = [drape.p(c[0], c[1], 0.05) for c in center]
    k_lat = min(k_lat, n - 1)
    a_hi = 0.85 if selected else 0.35
    for i in range(0, k_lat, 1):
        if i % 2 == 0:
            f = i / max(k_lat, 1)
            _add_capsule(scn, pts[i], pts[i + 1], 0.014 if selected else 0.008, list(rgb) + [a_hi - 0.35 * f])
    for i in range(k_lat + 2, n, 3):
        _add_sphere(scn, pts[i], 0.018 if selected else 0.012, list(rgb) + [0.22 if selected else 0.10])


def draw_box_wire(scn, center, mat, half, rgba, px: float = 1.6) -> None:
    hx, hy, hz = half
    c = [center + mat @ np.array([sx * hx, sy * hy, sz * hz])
         for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]
    for a, b in ((0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)):
        _add_line(scn, c[a], c[b], px, rgba)


def draw_circle_wire(scn, center, axis_mat, radius, rgba, px: float = 1.6, segs: int = 24) -> None:
    """Circle in the local XY plane of ``axis_mat`` (local Z = circle normal)."""
    pts = [center + axis_mat @ np.array([radius * math.cos(2 * math.pi * i / segs),
                                         radius * math.sin(2 * math.pi * i / segs), 0.0])
           for i in range(segs + 1)]
    for i in range(segs):
        _add_line(scn, pts[i], pts[i + 1], px, rgba)


GHOST_FILL = (0.20, 0.95, 0.85)
GHOST_EDGE = (0.55, 1.0, 0.95)


def draw_ghost_rover(scn, pos, yaw, fill_a: float = 0.20) -> None:
    """Translucent shaded chassis + crisp edge outline at the t + latency pose."""
    mat = rot_z(yaw)
    fill = list(GHOST_FILL) + [fill_a]
    edge = list(GHOST_EDGE) + [0.85]
    _add_box(scn, pos, (0.70, 0.40, 0.14), mat, fill)
    draw_box_wire(scn, pos, mat, (0.70, 0.40, 0.14), edge)
    wheel_mat = mat @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])
    for wx in (-0.55, 0.0, 0.55):
        for wy in (-HALF_TRACK, HALF_TRACK):
            wc = pos + mat @ np.array([wx, wy, WHEEL_Z])
            _add_cylinder(scn, wc, WHEEL_R, 0.06, wheel_mat, list(GHOST_FILL) + [fill_a * 0.8])
    fwd = pos + mat @ np.array([0.95, 0.0, 0.0])
    _add_line(scn, pos + mat @ np.array([0.70, 0, 0.14]), fwd + np.array([0, 0, 0.14]), 2.0, edge)


def draw_ghost_trailer(scn, axle_xy, yaw, z, rgba_fill, rgba_edge) -> None:
    mat = rot_z(yaw)
    c = np.array([axle_xy[0], axle_xy[1], z])
    bx, by, bz = TRAILER_BED
    _add_box(scn, c, (bx, by, bz), mat, rgba_fill)
    draw_box_wire(scn, c, mat, (bx, by, bz), rgba_edge)
    cyl_mat = mat @ np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
    mc = c + np.array([0, 0, bz + TRAILER_MODULE_R])
    _add_cylinder(scn, mc, TRAILER_MODULE_R, TRAILER_MODULE_HL, cyl_mat, rgba_fill)
    for sgn in (1, -1):
        draw_circle_wire(scn, mc + mat @ np.array([sgn * TRAILER_MODULE_HL, 0, 0]), cyl_mat,
                         TRAILER_MODULE_R, rgba_edge, 1.6, 20)
    for ang in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
        off = mat @ np.array([0, TRAILER_MODULE_R * math.cos(ang), TRAILER_MODULE_R * math.sin(ang)])
        _add_line(scn, mc + off + mat @ np.array([TRAILER_MODULE_HL, 0, 0]),
                  mc + off - mat @ np.array([TRAILER_MODULE_HL, 0, 0]), 1.4, rgba_edge)


def draw_rect_outline(scn, center, mat, hx, hy, rgba, width=0.025, z=None, dashed: int = 0) -> None:
    zz = center[2] if z is None else z
    corners = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        p = center + mat @ np.array([sx * hx, sy * hy, 0.0])
        p[2] = zz
        corners.append(p)
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        if dashed:
            pts = [a + (b - a) * (k / dashed) for k in range(dashed + 1)]
            _dashed(scn, pts, width, rgba)
        else:
            _add_capsule(scn, a, b, width, rgba)


def draw_ring(scn, center, radius, rgba, segments=32, z=None, width=0.03) -> None:
    zz = max(0.1, float(center[2]) - 0.25) if z is None else z
    pts = [
        np.array([center[0] + radius * math.cos(2 * math.pi * i / segments),
                  center[1] + radius * math.sin(2 * math.pi * i / segments), zz])
        for i in range(segments)
    ]
    for i in range(segments):
        _add_capsule(scn, pts[i], pts[(i + 1) % segments], width, rgba)


def draw_draped_ring(scn, drape: _Drape, cx, cy, radius, rgba, segments=24, width=0.012,
                     dashed: bool = False) -> None:
    pts = [drape.p(cx + radius * math.cos(2 * math.pi * i / segments),
                   cy + radius * math.sin(2 * math.pi * i / segments)) for i in range(segments + 1)]
    for i in range(segments):
        if dashed and i % 2:
            continue
        _add_capsule(scn, pts[i], pts[i + 1], width, rgba)


# --- top-level affordance pass -------------------------------------------------

def _rays_visible(sim: "VisorSim", rover: RoverState) -> Tuple[bool, bool]:
    """(forward fan, trailer rear fan) visibility - scenario-aware suppression."""
    if not sim.rays_on:
        return False, False
    v_cmd, _ = wheels_to_vw(rover.cmd.left, rover.cmd.right)
    moving = abs(v_cmd) > 0.02 or rover.speed > 0.05
    if sim.scenario == "crane":
        return moving, False             # parked carrier: never stab into the crane legs
    if sim.scenario == "trailer":
        return v_cmd > 0.02, v_cmd < -0.02
    return True, False


def populate_overlay_geoms(scn: mujoco.MjvScene, sim: VisorSim, pip: bool = False) -> None:
    """Append all VISOR spatial affordance geoms (call only in VISOR mode).

    ``pip``: egocentric Pilot Cam pass - the selected vehicle's own ghost /
    envelope would sit on the camera, so they are omitted there."""
    ov = sim.overlay
    fleet = sim.fleet
    lat = fleet.latency_s
    drape = _Drape(sim)
    unc = float(ov.get("unc_margin", 0.1))
    k_lat = ov["idx_lat"]
    for rover in fleet.rovers:
        selected = rover.index == fleet.selected
        rf = ov["rovers"][rover.index]
        fwd_rays, _ = _rays_visible(sim, rover)
        if fwd_rays:
            draw_rangefinder_rays(scn, sim.ray_cache.get(rover.index, []))
        parked = sim.scenario == "crane" and rover.speed < 0.05 and abs(rf["v"]) < 0.02
        if parked:
            continue  # drop-zone reticle owns the carrier; no redundant keep-out
        moving = abs(rf["v"]) > 0.02 or rover.speed > 0.05
        if moving and lat > 1e-6:
            draw_swept_ribbon(scn, drape, rf["center"], rf["yaws"], k_lat, 0.62 if selected else 0.45,
                              a0=0.22 if selected else 0.10, a1=0.06 if selected else 0.03)
        if moving:
            draw_prediction_arc(scn, drape, rf["center"], k_lat, selected=selected)
        pills = [rover_pill(rover.pos, rover.yaw)]
        if rover.variant == "tractor" and sim.trailer is not None:
            pills.append(trailer_pill(sim.trailer.center, sim.trailer.yaw))
        env_a = 0.70 if selected else 0.30
        if selected and pip and sim.crane is None:
            continue
        draw_envelope(scn, drape, pills, (1.0, 0.62, 0.22, env_a), 0.014 if selected else 0.010)
        if selected:
            outer = [(p[0], p[1], p[2], p[3], p[4] + unc) for p in pills]
            draw_envelope(scn, drape, outer, (1.0, 0.80, 0.35, 0.45), 0.010, dashed=True, n_arc=12)
            gpos, gyaw = rf["ghost"]
            if lat > 1e-6 and moving:
                draw_ghost_rover(scn, gpos, gyaw)

    # Proximity-reactive rock keep-outs (only near the selected vehicle).
    sel = sim.selected
    refs = [sel.pos[:2]] + ([sim.trailer.center[:2]] if sim.trailer is not None else [])
    for bid, rad in sim.rock_info:
        rp = sim.data.xpos[bid]
        d = min(math.hypot(rp[0] - r[0], rp[1] - r[1]) for r in refs) - rad
        if d < 6.0:
            a = 0.12 + 0.45 * (1.0 - max(d, 0.0) / 6.0)
            draw_draped_ring(scn, drape, rp[0], rp[1], rad + ROCK_KEEPOUT_MARGIN * 0.6,
                             (1.0, 0.35, 0.22, a), 28, 0.010, dashed=True)

    if sim.trailer is not None and "trailer" in ov:
        _draw_trailer_overlays(scn, sim, ov, drape, pip)
    if sim.crane is not None and "crane" in ov:
        _draw_crane_overlays(scn, sim, ov["crane"])


def _draw_hitch_gauge(scn, sim: VisorSim, psi_pred: float) -> None:
    tr = sim.trailer
    sel = sim.selected
    hz = tr.hitch[2] + 0.17
    c = np.array([tr.hitch[0], tr.hitch[1], hz])
    th_n = sel.yaw + math.pi
    R = 0.42

    def at(psi_deg, r):
        a = th_n + math.radians(psi_deg)
        return c + np.array([r * math.cos(a), r * math.sin(a), 0.0])

    for d0 in range(-45, 45, 3):
        lvl = gauge_level(abs(d0 + 1.5))
        col = risk_rgba(lvl, 0.40)
        _add_capsule(scn, at(d0, R), at(d0 + 3, R), 0.008, col)
    for tick in (-35, -25, 25, 35, 0):
        col = risk_rgba(gauge_level(abs(tick) + 0.1), 0.80) if tick else (0.9, 0.95, 1.0, 0.6)
        _add_line(scn, at(tick, R - 0.05), at(tick, R + 0.05), 2.0, col)
    psi_deg = math.degrees(tr.psi)
    lvl = gauge_level(abs(psi_deg))
    col = risk_rgba(lvl, 0.98)
    tip = at(float(np.clip(psi_deg, -45, 45)), R + 0.08)
    _add_capsule(scn, c, tip, 0.014, col)
    _add_sphere(scn, c, 0.03, col)
    _add_sphere(scn, at(float(np.clip(math.degrees(psi_pred), -45, 45)), R), 0.024, (0.85, 0.95, 1.0, 0.85))
    _add_label(scn, c + np.array([0, 0, 0.22]), f"hitch {psi_deg:+.0f} deg")


def _draw_dock_gate(scn, sim: VisorSim, dk: Dict[str, float], drape: _Drape) -> None:
    tr = sim.trailer
    face = TA_DOCK_FACE_X + 0.03
    zc = sim.world.pad_level + TA_DOCK_Z
    yz = np.array([[0, 0, 1.0], [1.0, 0, 0], [0, 1.0, 0]])  # circle in the y-z plane
    center = np.array([face, TA_DOCK_Y, zc])
    if tr.docked:
        col = (0.20, 1.0, 0.40, 0.95)
        draw_circle_wire(scn, center, yz, 0.70, col, 3.0, 40)
        ph = (tr.docked_time % 1.2) / 1.2
        draw_circle_wire(scn, center, yz, 0.70 + 0.45 * ph, (0.20, 1.0, 0.40, 0.75 * (1 - ph)), 2.5, 40)
        _add_cylinder(scn, np.array([face + 0.03, TA_DOCK_Y, zc]), 0.46, 0.03,
                      np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]]), (0.25, 1.0, 0.45, 0.30 + 0.2 * (1 - ph)))
        _add_label(scn, center + np.array([0.05, 0, 0.85]), "DOCKED - LATCH OK")
        return
    st = dk["status"]
    col = risk_rgba(st, 0.92)
    draw_circle_wire(scn, center, yz, 0.70, col, 3.0, 40)
    # Tolerance window for the hatch center (|lat| < 0.35 m)
    tz = 0.12
    for (y0, z0), (y1, z1) in ((((-DOCK_LAT_TOL, -tz), (DOCK_LAT_TOL, -tz))), (((-DOCK_LAT_TOL, tz), (DOCK_LAT_TOL, tz))),
                               (((-DOCK_LAT_TOL, -tz), (-DOCK_LAT_TOL, tz))), (((DOCK_LAT_TOL, -tz), (DOCK_LAT_TOL, tz)))):
        _add_line(scn, np.array([face, TA_DOCK_Y + y0, zc + z0]), np.array([face, TA_DOCK_Y + y1, zc + z1]),
                  1.6, (0.30, 1.0, 0.45, 0.75))
    # Predicted arrival (hatch footprint + heading tick) projected on the gate.
    py = TA_DOCK_Y + float(np.clip(dk["pred_lat_err"], -1.4, 1.4))
    pc = np.array([face + 0.02, py, zc])
    draw_circle_wire(scn, pc, yz, TRAILER_MODULE_R, col, 2.2, 28)
    _add_sphere(scn, pc, 0.035, col)
    ye = dk["pred_yaw_err"]
    _add_line(scn, pc, pc + np.array([0.6 * math.cos(ye), 0.6 * math.sin(ye), 0.0]), 2.5, col)
    # Ground guide corridor (|lat| tolerance) leading out of the port.
    for sy in (-DOCK_LAT_TOL, DOCK_LAT_TOL):
        pts = [drape.p(TA_DOCK_FACE_X + 0.15 * k, TA_DOCK_Y + sy, 0.03) for k in range(0, 21)]
        _dashed(scn, pts, 0.008, (0.30, 1.0, 0.45, 0.45))
    # Link: current hatch -> predicted arrival
    _add_line(scn, tr.hatch, pc, 1.2, col[:3] + [0.45])
    _add_label(scn, center + np.array([0.05, 0, 0.85]),
               f"pred {dk['pred_lat_err']:+.2f} m  {math.degrees(ye):+.1f} deg")


def _draw_trailer_overlays(scn, sim: VisorSim, ov, drape: _Drape, pip: bool = False) -> None:
    tr = sim.trailer
    tp = ov["trailer"]
    n = len(tp["psi"])
    lat = sim.fleet.latency_s
    k_lat = ov["idx_lat"]
    _, rear_rays = _rays_visible(sim, sim.selected)
    v0 = ov["rovers"][sim.fleet.selected]["v"]
    moving = abs(v0) > 0.02
    # (a) swept outer trailer envelope over the horizon, colored by predicted hitch risk.
    if moving:
        prev = None
        for k in range(0, n, 2):
            xy = tp["trailer_xy"][k]
            yaw = tp["trailer_yaw"][k]
            lvl = gauge_level(abs(math.degrees(tp["psi"][k])))
            a = 0.70 - 0.45 * k / n
            rgba = risk_rgba(lvl, a)
            nrm = np.array([-math.sin(yaw), math.cos(yaw)]) * TRAILER_HALF_W
            back = -np.array([math.cos(yaw), math.sin(yaw)]) * TRAILER_BED[0]
            cur = [drape.p(*(xy + back + s * nrm)) for s in (1, -1)]
            if prev is not None and (k <= k_lat or (k // 2) % 2 == 0):
                for j in range(2):
                    _add_capsule(scn, prev[j], cur[j], 0.012 if k <= k_lat else 0.008, rgba)
            prev = cur
    # (b) ghost trailer at t + latency (ghost rover drawn by the fleet pass)
    if lat > 1e-6 and moving and not (pip and sim.renderer_view == "rear"):
        gxy, gyaw = tp["trailer_xy"][k_lat], tp["trailer_yaw"][k_lat]
        lvl = gauge_level(abs(math.degrees(tp["psi"][k_lat])))
        fill = _lerp_rgba(list(GHOST_FILL) + [0.18], (1.0, 0.45, 0.15, 0.26), lvl / 2.0)
        edge = _lerp_rgba(list(GHOST_EDGE) + [0.85], (1.0, 0.55, 0.25, 0.9), lvl / 2.0)
        draw_ghost_trailer(scn, gxy, gyaw, tr.center[2], fill, edge)
    # (c) hitch-angle arc gauge at the physical hitch joint
    _draw_hitch_gauge(scn, sim, float(tp["psi"][k_lat]))
    # (d) habitat docking alignment gate
    if "dock" in ov:
        _draw_dock_gate(scn, sim, ov["dock"], drape)
    if rear_rays:
        draw_rangefinder_rays(scn, tr.rear_rays)


def _draw_crane_overlays(scn, sim: VisorSim, cf) -> None:
    c = sim.crane
    tip = c.tip
    k_lat = cf["k_lat"]
    resting = cf["resting"]
    lvl = sway_level(cf["sway_level_deg"])
    lat = sim.fleet.latency_s
    if not resting:
        # (a) graduated translucent 3D sway cone (stacked rings + ribs) from the boom tip
        depth = cf["L_eff"]
        th = cf["theta_env"]
        for f in (0.25, 0.5, 0.75, 1.0):
            col = level_rgba(lvl, 0.10 + 0.30 * f)
            ctr = tip + np.array([0.0, 0.0, -f * depth])
            draw_circle_wire(scn, ctr, np.eye(3), max(0.02, f * depth * math.tan(th)), col, 1.6 + 1.2 * f, 32)
        rb = depth * math.tan(th)
        base = tip + np.array([0.0, 0.0, -depth])
        for i in range(8):
            a = 2 * math.pi * i / 8
            _add_line(scn, tip, base + rb * np.array([math.cos(a), math.sin(a), 0.0]), 1.2,
                      level_rgba(lvl, 0.22))
        _add_label(scn, base + np.array([rb + 0.1, 0, 0]),
                   f"sway {cf['sway_now_deg']:.1f} | pred max {cf['sway_commit_deg']:.1f} deg")
        # (b) predicted swing trajectory arc -> ghost payload at t + latency
        cen = cf["centers"]
        for k in range(0, min(k_lat, len(cen) - 1)):
            if k % 2 == 0:
                f = k / max(k_lat, 1)
                _add_capsule(scn, cen[k], cen[k + 1], 0.012, (0.25, 0.95, 0.90, 0.85 - 0.4 * f))
        for k in range(k_lat + 2, len(cen), 3):
            _add_sphere(scn, cen[k], 0.016, (0.25, 0.95, 0.90, 0.18))
    if lat > 1e-6 and not resting:
        gc = cf["ghost_center"]
        R = frame_from_z(cf["ghost_axis"])
        _add_cylinder(scn, gc, PAYLOAD_R, PAYLOAD_HH, R, list(GHOST_FILL) + [0.18])
        edge = list(GHOST_EDGE) + [0.9]
        for sgn in (1, -1):
            draw_circle_wire(scn, gc + R[:, 2] * sgn * PAYLOAD_HH, R, PAYLOAD_R, edge, 1.8, 28)
        for i in range(4):
            a = 0.5 * math.pi * i + 0.4
            off = R @ np.array([PAYLOAD_R * math.cos(a), PAYLOAD_R * math.sin(a), 0.0])
            _add_line(scn, gc + off + R[:, 2] * PAYLOAD_HH, gc + off - R[:, 2] * PAYLOAD_HH, 1.4, edge)
        # (c) vertical 3D drop-line from the ghost payload onto the carrier flatbed
        bottom = gc - np.array([0, 0, PAYLOAD_HH])
        bz = cf["bed_c"][2] + 0.01
        if bottom[2] > bz:
            m = max(2, int((bottom[2] - bz) / 0.06))
            pts = [np.array([bottom[0], bottom[1], bottom[2] - (bottom[2] - bz) * i / m]) for i in range(m + 1)]
            _dashed(scn, pts, 0.0, risk_rgba(cf["status"], 0.85), line_px=2.0)
    # (d) drop-zone alignment reticle on the carrier flatbed
    st = cf["status"]
    near = cf["dist_bed"] < 3.0
    rz = cf["reticle"][2]
    bed_a = 0.85 if near else 0.35
    draw_rect_outline(scn, cf["bed_c"], cf["bed_m"], CARRIER_BED[0], CARRIER_BED[1],
                      risk_rgba(st, bed_a), 0.012, z=rz)
    draw_rect_outline(scn, cf["bed_c"], cf["bed_m"], CHOCK_SAFE[0] + PAYLOAD_R * 0.25, CHOCK_SAFE[1] + PAYLOAD_R * 0.25,
                      (0.3, 1.0, 0.45, 0.55 if near else 0.25), 0.007, z=rz, dashed=8)
    if near and not c.payload_on_bed:
        rcol = risk_rgba(st, 0.95)
        rc = cf["reticle"]
        draw_ring(scn, rc, PAYLOAD_R, rcol, 36, z=rz, width=0.014)
        draw_ring(scn, rc, 0.06, rcol, 12, z=rz, width=0.010)
        bm = cf["bed_m"]
        for d in (bm[:, 0], bm[:, 1]):
            d = np.array([d[0], d[1], 0.0])
            _add_capsule(scn, rc + d * (PAYLOAD_R + 0.04), rc + d * (PAYLOAD_R + 0.18), 0.009, rcol)
            _add_capsule(scn, rc - d * (PAYLOAD_R + 0.04), rc - d * (PAYLOAD_R + 0.18), 0.009, rcol)
        pl = cf["plumb"]
        if math.hypot(*(pl[:2] - cf["bed_c"][:2])) < 1.6:  # plumb point only over / near the bed
            for d in (np.array([0.09, 0, 0]), np.array([0, 0.09, 0])):
                _add_capsule(scn, pl - d, pl + d, 0.007, (0.95, 0.97, 1.0, 0.95))
            _add_line(scn, pl, rc + np.array([0, 0, 0.002]), 1.5, (0.95, 0.97, 1.0, 0.6))
    # (e) hoist tension bar near the boom tip
    tr = cf["tension_ratio"]
    lander = sim.data.xpos[c.lander]
    hdir = tip[:2] - lander[:2]
    hdir = hdir / (np.linalg.norm(hdir) + 1e-9)
    side = np.array([-hdir[1], hdir[0], 0.0])
    b0 = tip + side * 0.45 + np.array([0, 0, -1.0])
    H = 0.9
    frame = (0.85, 0.90, 0.95, 0.6)
    for s in (-0.04, 0.04):
        _add_line(scn, b0 + side * s, b0 + side * s + np.array([0, 0, H]), 1.4, frame)
    _add_line(scn, b0 - side * 0.04, b0 + side * 0.04, 1.4, frame)
    top = b0 + np.array([0, 0, H])
    _add_line(scn, top - side * 0.06, top + side * 0.06, 2.5, (1.0, 0.2, 0.15, 0.9))       # 120 N limit
    st_z = H * PAYLOAD_MASS * G_LUNAR / HOIST_TENSION_LIMIT
    _add_line(scn, b0 + np.array([0, 0, st_z]) - side * 0.05, b0 + np.array([0, 0, st_z]) + side * 0.05,
              1.4, (0.9, 0.95, 1.0, 0.7))                                                    # static m*g
    fill = float(np.clip(tr, 0.0, 1.1)) * H
    if fill > 0.01:
        _add_capsule(scn, b0, b0 + np.array([0, 0, fill]), 0.022, tension_rgba(tr, 0.9))
    _add_label(scn, top + np.array([0, 0, 0.1]), f"T {c.tension:.0f} N")


def tension_rgba(ratio: float, alpha: float = 1.0) -> List[float]:
    cyan = (0.15, 0.85, 1.0, alpha)
    amber = (1.0, 0.70, 0.10, alpha)
    red = (1.0, 0.12, 0.10, alpha)
    if ratio < 0.6:
        return list(cyan)
    if ratio < 0.85:
        return _lerp_rgba(cyan, amber, (ratio - 0.6) / 0.25)
    return _lerp_rgba(amber, red, (ratio - 0.85) / 0.15)


# --- physical world decorations (drawn in BOTH modes) ----------------------------

def populate_world_decor(scn: mujoco.MjvScene, sim: VisorSim) -> None:
    """Sagging hoist rope, boom rope run and rotating winch drum (not affordances)."""
    c = sim.crane
    if c is None:
        return
    d = sim.data
    tip, eye = c.tip, c.top
    chord = eye - tip
    D = float(np.linalg.norm(chord)) + 1e-9
    S = D + c.slack
    sag = math.sqrt(max(0.0, 3.0 * D * (S - D) / 8.0))
    u = chord / D
    g_perp = np.array([0.0, 0.0, -1.0]) - u * (-u[2])
    if np.linalg.norm(g_perp) < 0.25:  # near-vertical slack rope bows sideways
        lander = d.xpos[c.lander]
        g_perp = np.array([tip[0] - lander[0], tip[1] - lander[1], 0.0])
    g_perp = g_perp / (np.linalg.norm(g_perp) + 1e-9)
    if sim.visor_on:
        col = tension_rgba(c.tension / HOIST_TENSION_LIMIT, 1.0)
        if c.slack > 0.02:
            col = [0.85, 0.85, 0.88, 1.0]
    else:
        col = [0.72, 0.72, 0.75, 1.0]
    segs = 16
    pts = [tip + chord * (i / segs) + g_perp * (4.0 * sag * (i / segs) * (1 - i / segs)) for i in range(segs + 1)]
    for i in range(segs):
        _add_capsule(scn, pts[i], pts[i + 1], 0.009, col)
    # Winch drum on the turret (rotates with paid-out cable) + rope run to the tip.
    tb = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_BODY, "crane_turret")
    tpos, tmat = d.xpos[tb], d.xmat[tb].reshape(3, 3)
    drum_c = tpos + tmat @ np.array([-0.42, 0.0, 0.34])
    dmat = tmat @ np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])  # axis = turret y
    _add_cylinder(scn, drum_c, 0.13, 0.17, dmat, (0.30, 0.30, 0.33, 1.0))
    for side in (-1, 1):
        _add_cylinder(scn, drum_c + tmat @ np.array([0, side * 0.18, 0]), 0.17, 0.012, dmat, (0.88, 0.55, 0.15, 1))
    ang = c.cable / 0.13
    for k in range(3):
        a = ang + 2.0 * math.pi * k / 3
        off = tmat @ np.array([0.135 * math.cos(a), 0.0, 0.135 * math.sin(a)])
        _add_box(scn, drum_c + off, (0.02, 0.165, 0.012), tmat @ np.array(
            [[math.cos(a), 0, -math.sin(a)], [0, 1, 0], [math.sin(a), 0, math.cos(a)]]), (0.85, 0.85, 0.80, 1))
    _add_capsule(scn, drum_c + tmat @ np.array([0, 0, 0.13]), tip + np.array([0, 0, 0.06]), 0.006,
                 (0.65, 0.65, 0.68, 1.0))


# ---------------------------------------------------------------------------
# Renderer (3-pass: overview + Pilot Cam PiP + HUD) - shared by GUI & capture
# ---------------------------------------------------------------------------

def set_free_camera(cam: mujoco.MjvCamera, eye: np.ndarray, target: np.ndarray) -> None:
    """
    Aim a MuJoCo free camera from ``eye`` at ``target``.

    MuJoCo places a free camera at ``lookat - distance * forward`` with
    ``forward = (cos el cos az, cos el sin az, sin el)``; so az/el must
    describe the eye -> target direction (the previous implementation used
    target -> eye, which mirrored the Pilot Cam to ~15 m ahead of the rover).
    """
    fwd = np.asarray(target, dtype=np.float64) - np.asarray(eye, dtype=np.float64)
    dist = float(np.linalg.norm(fwd))
    if dist < 1e-6:
        fwd, dist = np.array([1.0, 0.0, 0.0]), 1.0
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = target
    cam.distance = dist
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = float(np.clip(math.degrees(math.asin(np.clip(fwd[2] / dist, -1, 1))), -89.0, 89.0))


# mjr_overlay metrics measured offscreen (fonts 100/150/200): line pitch is
# exactly charHeight + 5 px and the backing box is inset 6 px from the rect.
OVERLAY_LINE_EXTRA = 5
OVERLAY_INSET = 6


def font_scale_for(ui_scale: float) -> int:
    if ui_scale < 1.2:
        return int(mujoco.mjtFontScale.mjFONTSCALE_100)
    if ui_scale < 1.75:
        return int(mujoco.mjtFontScale.mjFONTSCALE_150)
    return int(mujoco.mjtFontScale.mjFONTSCALE_200)


def _rect(x: float, y_top: float, w: float, h: float, fb_h: int) -> mujoco.MjrRect:
    """Top-left (x, y_top, w, h) in fb px -> bottom-left MjrRect."""
    return mujoco.MjrRect(int(round(x)), int(round(fb_h - y_top - h)), max(1, int(round(w))), max(1, int(round(h))))


class VisorRenderer:
    """Owns the GL context, scenes and cameras for one VisorSim instance."""

    def __init__(self, sim: VisorSim, ui_scale: float = 1.0):
        self.sim = sim
        self.cam = CameraState(
            sim.world.camera.lookat.copy(), sim.world.camera.distance,
            sim.world.camera.azimuth, sim.world.camera.elevation,
        )
        self.mj_cam = mujoco.MjvCamera()
        self.pilot_cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.pert = mujoco.MjvPerturb()
        self.scn = mujoco.MjvScene(sim.model, maxgeom=20000)
        self.scn_pip = mujoco.MjvScene(sim.model, maxgeom=20000)
        self.ui_scale = ui_scale
        self.font_scale = font_scale_for(ui_scale)
        self.ctx = mujoco.MjrContext(sim.model, self.font_scale)
        mujoco.mjr_uploadHField(sim.model, self.ctx, 0)
        if sim.tex_id >= 0:
            mujoco.mjr_uploadTexture(sim.model, self.ctx, sim.tex_id)
        self.pilot_view = "fwd"  # fwd | rear (trailer)
        self.hud_mode = "full"   # full | compact | none
        self.show_pip = True
        self.widgets: List[UIRect] = []
        self.panel = UIRect(0, 0, 0, 0, "", "panel")
        self._apply_cam()

    def free(self) -> None:
        try:
            self.ctx.free()
        except Exception:
            pass

    def reset_camera(self) -> None:
        wc = self.sim.world.camera
        self.cam.lookat[:] = wc.lookat
        self.cam.distance, self.cam.azimuth, self.cam.elevation = wc.distance, wc.azimuth, wc.elevation
        self.cam.follow = False

    def set_ui_scale(self, s: float) -> None:
        fs = font_scale_for(s)
        self.ui_scale = s
        if fs != self.font_scale:
            mujoco.mjr_changeFont(fs, self.ctx)
            self.font_scale = fs

    def _apply_cam(self) -> None:
        if self.cam.follow:
            self.cam.lookat[:] = self.cam.lookat * 0.85 + self.sim.selected.pos * 0.15
        self.mj_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.mj_cam.lookat[:] = self.cam.lookat
        self.mj_cam.distance = self.cam.distance
        self.mj_cam.azimuth = self.cam.azimuth
        self.mj_cam.elevation = float(np.clip(self.cam.elevation, -89.0, 89.0))

    def pilot_label(self) -> str:
        sim = self.sim
        if sim.crane is not None:
            return "PILOT CAM - CRANE BOOM-TIP"
        if sim.trailer is not None:
            return "PILOT CAM - ROVER 1 " + ("REAR HITCH (V)" if self.pilot_view == "rear" else "FWD MAST (V)")
        return f"PILOT CAM - ROVER {sim.fleet.selected + 1}"

    def _update_pilot_camera(self) -> None:
        sim = self.sim
        up = np.array([0.0, 0.0, 1.0])
        if sim.crane is not None:
            c = sim.crane
            lander = sim.data.xpos[c.lander]
            hdir = c.tip[:2] - lander[:2]
            hdir = np.array([hdir[0], hdir[1], 0.0]) / (np.linalg.norm(hdir) + 1e-9)
            side = np.array([-hdir[1], hdir[0], 0.0])
            # Just past and above the boom tip, offset sideways: the truss is
            # behind the camera, the cable / payload / carrier bed below it.
            eye = c.tip + hdir * 1.0 + side * 0.7 + up * 1.2
            bed = sim.overlay.get("crane", {}).get("bed_c", c.payload_pos)
            target = 0.5 * c.payload_pos + 0.5 * np.asarray(bed)
            set_free_camera(self.pilot_cam, eye, target)
            return
        sel = sim.selected
        fwd = sel.mat[:, 0].copy()
        if sim.trailer is not None and self.pilot_view == "rear":
            tr = sim.trailer
            # Elevated rear mast: looks over the habitat module at the hitch,
            # trailer bed and the ground the trailer is backing into.
            eye = sel.pos - fwd * 0.40 + up * 1.90
            back = np.array([-math.cos(tr.yaw), -math.sin(tr.yaw), 0.0])
            target = tr.center + back * 3.2
            target[2] = tr.center[2] - 0.34
            set_free_camera(self.pilot_cam, eye, target)
            return
        # Forward mast: ahead of the 0.70 m bumper and above the deck so the
        # 0.12 m near plane never sits inside the chassis or terrain.
        eye = sel.pos + fwd * 0.95 + up * 0.55
        target = sel.pos + fwd * 7.0 - up * 0.60
        set_free_camera(self.pilot_cam, eye, target)

    # --- 3D passes ---------------------------------------------------------

    def _render_scene(self, scn, camera, viewport, boost: bool) -> None:
        m = self.sim.model
        saved = None
        if boost:
            saved = (np.array(m.vis.headlight.ambient), np.array(m.vis.headlight.diffuse))
            m.vis.headlight.ambient[:] = (0.32, 0.32, 0.36)
            m.vis.headlight.diffuse[:] = (0.70, 0.68, 0.60)
        try:
            mujoco.mjv_updateScene(m, self.sim.data, self.opt, self.pert, camera,
                                   mujoco.mjtCatBit.mjCAT_ALL, scn)
            populate_world_decor(scn, self.sim)
            if self.sim.visor_on:
                self.sim.renderer_view = self.pilot_view
                populate_overlay_geoms(scn, self.sim, pip=scn is self.scn_pip)
            mujoco.mjr_render(viewport, scn, self.ctx)
        finally:
            if saved is not None:
                m.vis.headlight.ambient[:] = saved[0]
                m.vis.headlight.diffuse[:] = saved[1]

    def _update_world_lamps(self) -> None:
        """Physical lamp states (both modes): reverse strobes, airlock beacons."""
        sim = self.sim
        m = sim.model
        t = sim.time
        tr = sim.trailer
        if tr is None:
            return
        v_cmd, _ = wheels_to_vw(sim.selected.cmd.left, sim.selected.cmd.right)
        reversing = v_cmd < -0.02
        blink = (t * 2.5) % 1.0 < 0.5
        on = reversing and blink
        for g in tr.strobes:
            m.geom_rgba[g] = (1.0, 0.62, 0.08, 1.0) if on else (0.30, 0.17, 0.04, 1.0)
        if tr.lamp >= 0:
            m.light_diffuse[tr.lamp] = (0.55, 0.35, 0.08) if on else (0.0, 0.0, 0.0)
        if tr.docked:
            bcol = (0.25, 1.0, 0.40, 1.0)
        elif tr.dock_gap < 5.0 and reversing:
            bcol = (1.0, 0.72, 0.10, 1.0) if (t % 1.0) < 0.5 else (0.35, 0.25, 0.05, 1.0)
        else:
            bcol = (0.40, 0.30, 0.08, 1.0)
        for g in tr.beacons:
            m.geom_rgba[g] = bcol

    def render(self, fb_w: int, fb_h: int, offscreen: bool = False,
               viewport: Optional[mujoco.MjrRect] = None) -> None:
        """
        Render overview (+ optional Pilot Cam PiP) + HUD into ``viewport``
        (default: the full framebuffer). ``hud_mode`` = full | compact | none.
        """
        buf = mujoco.mjtFramebuffer.mjFB_OFFSCREEN if offscreen else mujoco.mjtFramebuffer.mjFB_WINDOW
        mujoco.mjr_setBuffer(buf, self.ctx)
        self._apply_cam()
        self._update_pilot_camera()
        self._update_world_lamps()
        s = self.ui_scale
        vp = viewport if viewport is not None else mujoco.MjrRect(0, 0, fb_w, fb_h)

        # Pass 1: exocentric overview
        self._render_scene(self.scn, self.mj_cam, vp, boost=False)

        # Pass 2: bottom-right Pilot Cam (mjr_render clears its own viewport)
        pip_vp = mujoco.MjrRect(vp.left + vp.width, vp.bottom, 0, 0)
        if self.show_pip:
            margin = int(round(16 * s))
            pip_w = int(vp.width * 0.30)
            pip_h = int(min(vp.height * 0.34, pip_w * 0.62))
            pip_vp = mujoco.MjrRect(vp.left + vp.width - pip_w - margin, vp.bottom + margin, pip_w, pip_h)
            border = max(2, int(round(3 * s)))
            mujoco.mjr_rectangle(
                mujoco.MjrRect(pip_vp.left - border, pip_vp.bottom - border,
                               pip_w + 2 * border, pip_h + 2 * border),
                0.15, 0.85, 0.75, 1.0,
            )
            self._render_scene(self.scn_pip, self.pilot_cam, pip_vp, boost=True)
            ch = self.ctx.charHeight
            pad = int(round(6 * s))
            label = self.pilot_label()
            lw = self._text_w(label) + 2 * pad
            lab_rect = mujoco.MjrRect(pip_vp.left, pip_vp.bottom + pip_h - ch - pad, lw, ch + pad)
            mujoco.mjr_label(lab_rect, mujoco.mjtFont.mjFONT_NORMAL, label,
                             0.04, 0.05, 0.07, 0.80, 0.85, 1.0, 0.95, self.ctx)

        # Pass 3: HUD on top of both viewports
        if self.hud_mode == "full":
            self._draw_hud(fb_w, fb_h, pip_vp)
        elif self.hud_mode == "compact":
            self._draw_compact_hud(vp, fb_h)

    def _draw_compact_hud(self, vp: mujoco.MjrRect, fb_h: int) -> None:
        """Small high-contrast readout for paper figures / split videos."""
        sim = self.sim
        ctx = self.ctx
        font = mujoco.mjtFont.mjFONT_NORMAL
        s = self.ui_scale
        pad = max(6, int(round(10 * s)))
        ch = ctx.charHeight
        badge = "VISOR" if sim.visor_on else "BASELINE"
        bcol = (0.10, 0.45, 0.30) if sim.visor_on else (0.55, 0.38, 0.08)
        rows = [("RTT", f"{sim.fleet.latency_s:.1f} s  {sim.delay_mode}"), ("t", f"{sim.time:.1f} s")]
        if sim.trailer is not None:
            tr = sim.trailer
            rows.append(("Hitch", f"{math.degrees(tr.psi):+.1f} deg"))
            rows.append(("Dock lat/yaw", f"{tr.dock_lat:+.2f} m {math.degrees(tr.dock_yaw):+.1f} deg"))
            if tr.docked:
                rows.append(("Gate", "DOCKED"))
        if sim.crane is not None:
            c = sim.crane
            rows.append(("Sway", f"{math.degrees(math.hypot(*c.sway)):.1f} deg"))
            rows.append(("Tension", f"{c.tension:.0f} N  {'LATCHED' if c.latched else 'RELEASED'}"))
        if sim.demo_active and sim.demo_phase:
            rows.append(("Phase", sim.demo_phase))
        col1 = max(self._text_w(a) for a, _ in rows)
        col2 = max(self._text_w(b) for _, b in rows)
        w = col1 + col2 + int(1.6 * ch) + 2 * OVERLAY_INSET
        pitch = ch + OVERLAY_LINE_EXTRA
        h = len(rows) * pitch + 2 * OVERLAY_INSET + 2
        x0 = vp.left + pad
        y_top = fb_h - (vp.bottom + vp.height) + pad
        btn_h = ch + 2 * max(4, int(round(5 * s)))
        bw = max(self._text_w(badge) + 2 * pad, w)
        mujoco.mjr_label(_rect(x0, y_top, bw, btn_h, fb_h), font, badge, *bcol, 0.92, 1.0, 1.0, 1.0, ctx)
        mujoco.mjr_rectangle(_rect(x0, y_top + btn_h + 4, bw, h, fb_h), 0.03, 0.04, 0.06, 0.72)
        mujoco.mjr_overlay(font, mujoco.mjtGridPos.mjGRID_TOPLEFT, _rect(x0, y_top + btn_h + 4, bw, h, fb_h),
                           "\n".join(a for a, _ in rows), "\n".join(b for _, b in rows), ctx)

    # --- HUD ---------------------------------------------------------------

    def _text_w(self, text: str) -> int:
        cw = self.ctx.charWidth
        return int(sum(cw[ord(ch)] if ord(ch) < 127 else cw[ord("?")] for ch in text))

    def _button_specs(self) -> List[List[Tuple[str, str, int, Tuple[float, float, float]]]]:
        sim = self.sim
        on = (0.10, 0.55, 0.45)
        off = (0.14, 0.16, 0.20)
        rows = []
        rows.append([
            (f"[ {SCENARIO_BUTTONS[s]} ]", "scenario", i, on if sim.scenario == s else off)
            for i, s in enumerate(SCENARIOS)
        ])
        rr = []
        if sim.scenario == "wander":
            for i in range(len(sim.fleet.rovers)):
                rr.append((f"[ Rover {i + 1} ]", "rover", i, on if i == sim.fleet.selected else off))
            auto_on = sim.selected.cmd.mode == "AUTO"
            rr.append(("[ Auto Wander ]", "auto", -1, (0.12, 0.40, 0.55) if auto_on else (0.40, 0.22, 0.12)))
        else:
            who = "Carrier" if sim.scenario == "crane" else "Rover 1"
            rr.append((f"[ {who} ]", "rover", 0, on))
            rr.append(("[ Auto Demo ]", "auto", -1, (0.12, 0.40, 0.55) if sim.demo_active else (0.40, 0.22, 0.12)))
        rows.append(rr)
        rows.append([
            ("[ VISOR: ON ]" if sim.visor_on else "[ BASELINE ]", "visor", -1,
             (0.10, 0.55, 0.30) if sim.visor_on else (0.55, 0.38, 0.08)),
            (f"[ Delay: {sim.delay_mode} ]", "delay", -1,
             (0.16, 0.30, 0.50) if sim.delay_mode == "PREVIEW" else (0.60, 0.18, 0.18)),
            ("[ Stop & Log ]" if sim.trial is not None else "[ Start Trial ]", "trial", -1,
             (0.70, 0.12, 0.12) if sim.trial is not None else off),
            ("[ Rec CSV: ON ]" if sim.recorder is not None else "[ Rec CSV: OFF ]", "rollout", -1,
             (0.70, 0.12, 0.12) if sim.recorder is not None else off),
            ("[ Rays: ON ]" if sim.rays_on else "[ Rays: OFF ]", "rays", -1,
             (0.12, 0.32, 0.34) if sim.rays_on else off),
        ])
        if sim.crane is not None:
            rows[-1].append(("[ Hook: LATCHED ]" if sim.crane.latched else "[ Hook: RELEASED ]", "hook", -1,
                             (0.45, 0.35, 0.10) if sim.crane.latched else (0.12, 0.40, 0.22)))
        return rows

    def help_lines(self) -> List[str]:
        sc = self.sim.scenario
        trial_key = "Shift+L" if sc == "crane" else "L"
        if sc == "crane":
            first = ["J/L slew | U/O luff | I/K hoist in/out | E hook latch/release | WASD carrier | Space brake"]
        elif sc == "trailer":
            first = ["WASD drive (S reverses) | V fwd/rear cam | Space brake"]
        else:
            first = ["WASD drive | 1-3/Tab select | Space auto wander"]
        return first + [
            f"[/] RTT | B visor/baseline | T delay | X rays | {trial_key} trial | G rec CSV | F1-F3 scenario",
            "C follow | R reset cam | LMB/RMB orbit | MMB pan | Scroll zoom",
        ]

    def _wrap(self, lines: List[str], max_w: int) -> List[str]:
        out = []
        for line in lines:
            if self._text_w(line) <= max_w:
                out.append(line)
                continue
            parts = line.split(" | ")
            cur = ""
            for p in parts:
                cand = p if not cur else cur + " | " + p
                if self._text_w(cand) <= max_w or not cur:
                    cur = cand
                else:
                    out.append(cur)
                    cur = p
            if cur:
                out.append(cur)
        return out

    def _draw_hud(self, fb_w: int, fb_h: int, pip_vp: mujoco.MjrRect) -> None:
        """
        Top-left HUD panel laid out in framebuffer px from live font metrics,
        so rows / buttons / slider never overlap at any DPI or font scale.
        All overlay strings are pure ASCII (MuJoCo bitmap fonts).
        """
        sim = self.sim
        s = self.ui_scale
        ctx = self.ctx
        ch = ctx.charHeight
        font = mujoco.mjtFont.mjFONT_NORMAL
        pad = max(6, int(round(10 * s)))
        gap = max(4, int(round(7 * s)))
        bpad = max(6, int(round(10 * s)))
        btn_h = ch + 2 * max(4, int(round(5 * s)))
        x0 = y0 = max(6, int(round(10 * s)))

        status = sim.status_rows()
        col1 = max(self._text_w(a) for a, _ in status)
        col2 = max(self._text_w(b) for _, b in status)
        opad = OVERLAY_INSET  # mjr_overlay draws its box 6 px inside the rect
        pitch = ch + OVERLAY_LINE_EXTRA  # measured mjr_overlay line pitch
        status_w = col1 + col2 + int(1.6 * ch) + 2 * opad
        status_h = len(status) * pitch + 2 * opad + 2

        max_panel_w = max(status_w, int(0.50 * fb_w))
        widgets: List[UIRect] = []
        rows_layout = []
        for row in self._button_specs():
            line, line_w = [], 0
            for (label, kind, val, color) in row:
                w = self._text_w(label) + 2 * bpad
                if line and line_w + gap + w > max_panel_w - 2 * pad:
                    rows_layout.append(line)
                    line, line_w = [], 0
                line.append((label, kind, val, color, w))
                line_w += (gap if len(line) > 1 else 0) + w
            if line:
                rows_layout.append(line)

        readout = (
            f"RTT {sim.fleet.latency_s:.2f} s  [{LATENCY_MIN:.0f}-{LATENCY_MAX:.0f} s]  ([ / ])"
        )
        slider_w = int(round(230 * s))
        readout_w = self._text_w(readout) + 2 * bpad
        rows_w = [sum(it[4] for it in ln) + gap * (len(ln) - 1) for ln in rows_layout]
        panel_w = max([status_w, slider_w + gap + readout_w] + rows_w) + 2 * pad

        y = y0 + pad
        status_top = y
        y += status_h + gap
        for ln in rows_layout:
            x = x0 + pad
            for (label, kind, val, color, w) in ln:
                widgets.append(UIRect(x, y, w, btn_h, label, kind, val))
                widgets[-1].color = color  # type: ignore[attr-defined]
                x += w + gap
            y += btn_h + gap
        slider_y = y
        y += btn_h
        panel_h = y + pad - y0
        self.panel = UIRect(x0, y0, panel_w, panel_h, "", "panel")

        # 1) panel background
        mujoco.mjr_rectangle(_rect(x0, y0, panel_w, panel_h, fb_h), 0.04, 0.05, 0.07, 0.78)
        # 2) two-column telemetry block
        mujoco.mjr_overlay(
            font, mujoco.mjtGridPos.mjGRID_TOPLEFT,
            _rect(x0 + pad, status_top, panel_w - 2 * pad, status_h, fb_h),
            "\n".join(a for a, _ in status), "\n".join(b for _, b in status), ctx,
        )
        # 3) buttons (mjr_label = filled rect + centered text)
        for w in widgets:
            r, g, b = w.color  # type: ignore[attr-defined]
            mujoco.mjr_label(_rect(w.x, w.y, w.w, w.h, fb_h), font, w.label,
                             r, g, b, 0.92, 0.95, 0.97, 1.0, ctx)
        # 4) latency slider + readout to the right of the track
        th = max(8, int(round(12 * s)))
        tx = x0 + pad
        ty = slider_y + (btn_h - th) / 2
        track = UIRect(tx, slider_y, slider_w, btn_h, "latency", "slider_track")
        mujoco.mjr_rectangle(_rect(tx, ty, slider_w, th, fb_h), 0.16, 0.18, 0.22, 0.95)
        t = (sim.fleet.latency_s - LATENCY_MIN) / (LATENCY_MAX - LATENCY_MIN)
        mujoco.mjr_rectangle(_rect(tx, ty, max(1, slider_w * t), th, fb_h), 0.12, 0.78, 0.88, 0.95)
        for mark in (2.6, 4.0, 6.0):  # SCHEMA.md sweep ticks
            mx = tx + slider_w * (mark - LATENCY_MIN) / (LATENCY_MAX - LATENCY_MIN)
            mujoco.mjr_rectangle(_rect(mx - 1, ty - 3 * s, 2, th + 6 * s, fb_h), 0.9, 0.9, 0.9, 0.55)
        kw = max(8, int(round(12 * s)))
        kx = tx + t * (slider_w - kw)
        mujoco.mjr_rectangle(_rect(kx, slider_y + 2, kw, btn_h - 4, fb_h), 0.95, 0.95, 0.98, 1.0)
        mujoco.mjr_label(_rect(tx + slider_w + gap, slider_y, readout_w, btn_h, fb_h), font, readout,
                         0.04, 0.05, 0.07, 0.0, 0.85, 0.95, 1.0, ctx)
        widgets.append(track)
        self.widgets = widgets

        # 5) top-right mode badge (falls back above the PiP if it would collide)
        badge = "MODE: VISOR" if sim.visor_on else "MODE: BASELINE (raw scene + 2D telemetry)"
        if sim.trial is not None:
            badge += f" | TRIAL: REC {sim.trial.elapsed:.1f}s"
        bw = self._text_w(badge) + 2 * bpad
        bx = fb_w - bw - x0
        by = y0
        if bx < x0 + panel_w + gap:
            bx = fb_w - bw - x0
            by = fb_h - (pip_vp.bottom + pip_vp.height) - btn_h - 3 * gap
        bcol = (0.10, 0.45, 0.30) if sim.visor_on else (0.55, 0.38, 0.08)
        if sim.trial is not None:
            bcol = (0.65, 0.12, 0.12)
        mujoco.mjr_label(_rect(bx, by, bw, btn_h, fb_h), font, badge, *bcol, 0.88, 1.0, 1.0, 1.0, ctx)

        # 6) bottom-left help, wrapped to stay clear of the PiP inset & panel
        help_max_w = max(80, pip_vp.left - 2 * x0 - 2 * opad)
        lines = self._wrap(self.help_lines(), help_max_w)
        help_h = len(lines) * pitch + 2 * opad
        if fb_h - help_h - x0 > y0 + panel_h + gap:
            mujoco.mjr_overlay(
                font, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                mujoco.MjrRect(x0, x0, help_max_w + 2 * opad, help_h),
                "\n".join(lines), "", ctx,
            )

    def hit_test(self, px: float, py: float) -> Optional[UIRect]:
        for w in reversed(self.widgets):
            if w.contains(px, py):
                return w
        return None


# ---------------------------------------------------------------------------
# Interactive GLFW application
# ---------------------------------------------------------------------------

class VisorApp:
    """Interactive VISOR window with on-the-fly scenario switching."""

    def __init__(self, settings: SimSettings, record: bool):
        from mujoco.glfw import glfw  # lazy: headless runs never touch GLFW
        self.glfw = glfw
        self.settings = settings
        self.record_on_start = record
        if not glfw.init():
            raise RuntimeError("Could not initialize GLFW")
        glfw.window_hint(glfw.SAMPLES, 4)
        self.window = glfw.create_window(WINDOW_W, WINDOW_H, "VISOR - Lunar South Pole", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("Could not create GLFW window")
        glfw.make_context_current(self.window)
        glfw.swap_interval(1)

        self.keys_down: Dict[int, bool] = {}
        self.button_left = self.button_middle = self.button_right = False
        self.last_x = self.last_y = 0.0
        self.shift_down = False
        self.dragging_slider = False
        self._running = True
        self.pending_scenario: Optional[Tuple[str, bool]] = None
        self.sim: Optional[VisorSim] = None
        self.renderer: Optional[VisorRenderer] = None
        self._build(settings.scenario, settings.auto_demo)

        glfw.set_key_callback(self.window, self._on_key)
        glfw.set_cursor_pos_callback(self.window, self._on_cursor)
        glfw.set_mouse_button_callback(self.window, self._on_mouse_button)
        glfw.set_scroll_callback(self.window, self._on_scroll)

    # --- scenario lifecycle -------------------------------------------------

    def _build(self, scenario: str, auto_demo: bool) -> None:
        recording = self.record_on_start
        if self.sim is not None:
            recording = self.sim.recorder is not None
            self.settings.latency_s = self.sim.fleet.latency_s
            self.settings.visor_on = self.sim.visor_on
            self.settings.delay_mode = self.sim.delay_mode
            self.sim.close()
        if self.renderer is not None:
            self.renderer.free()
            self.renderer = None
        self.settings.scenario = scenario
        self.settings.auto_demo = auto_demo
        self.sim = VisorSim(self.settings)
        self.renderer = VisorRenderer(self.sim, self._ui_scale())
        if recording:
            self.sim.start_recording()
        print(f"[VISOR] scenario -> {scenario} (auto-demo={auto_demo}); gravity={self.sim.model.opt.gravity}")

    def _ui_scale(self) -> float:
        glfw = self.glfw
        win_w, _ = glfw.get_window_size(self.window)
        fb_w, _ = glfw.get_framebuffer_size(self.window)
        ratio = fb_w / max(win_w, 1)
        try:
            cs = glfw.get_window_content_scale(self.window)[0]
        except Exception:
            cs = 1.0
        return float(max(ratio, cs, 1.0))

    def _fb_scale(self) -> float:
        win_w, _ = self.glfw.get_window_size(self.window)
        fb_w, _ = self.glfw.get_framebuffer_size(self.window)
        return fb_w / max(win_w, 1)

    # --- input --------------------------------------------------------------

    def operator_input(self) -> OperatorInput:
        k = self.keys_down
        op = OperatorInput()
        w, a, s, d = (k.get(K(c), False) for c in "WASD")
        if w or a or s or d:
            op.drive_active = True
            op.v = MAN_V * ((1 if w else 0) - (1 if s else 0))
            op.w = MAN_W * ((1 if a else 0) - (1 if d else 0))
        if self.sim is not None and self.sim.crane is not None:
            op.slew = SLEW_RATE * ((1 if k.get(K("J")) else 0) - (1 if k.get(K("L")) else 0))
            op.luff = LUFF_RATE * ((1 if k.get(K("U")) else 0) - (1 if k.get(K("O")) else 0))
            op.hoist = HOIST_RATE * ((1 if k.get(K("K")) else 0) - (1 if k.get(K("I")) else 0))
        return op

    def _on_key(self, window, key, scancode, action, mods) -> None:
        glfw = self.glfw
        sim = self.sim
        if action == glfw.PRESS:
            self.keys_down[key] = True
            self.shift_down = bool(mods & MOD_SHIFT)
            if key == KEY_ESCAPE:
                self._running = False
            elif key == KEY_TAB:
                sim.fleet.cycle()
            elif key in (K("1"), K("2"), K("3")):
                sim.fleet.select(key - K("1"))
            elif key == KEY_SPACE:
                sim.brake()
            elif key == KEY_LBRACKET:
                sim.fleet.nudge_latency(-LATENCY_STEP)
            elif key == KEY_RBRACKET:
                sim.fleet.nudge_latency(LATENCY_STEP)
            elif key == K("C"):
                self.renderer.cam.follow = not self.renderer.cam.follow
            elif key == K("R"):
                self.renderer.reset_camera()
            elif key == K("B"):
                sim.toggle_visor()
            elif key == K("T"):
                sim.toggle_delay()
            elif key == K("G"):
                sim.toggle_recording()
            elif key == K("X"):
                sim.toggle_rays()
            elif key == K("E") and sim.crane is not None:
                if not sim.toggle_latch():
                    print("[VISOR] hook latch: re-latch needs the hook on the module lugs")
            elif key == K("V") and sim.trailer is not None:
                r = self.renderer
                r.pilot_view = "rear" if r.pilot_view == "fwd" else "fwd"
            elif key == K("L") and (mods & MOD_SHIFT or sim.crane is None):
                sim.toggle_trial()
            elif key in (KEY_F1, KEY_F2, KEY_F3):
                self.pending_scenario = (SCENARIOS[key - KEY_F1], self.settings.auto_demo)
        elif action == glfw.RELEASE:
            self.keys_down[key] = False
            if key in (KEY_LSHIFT, KEY_RSHIFT):
                self.shift_down = bool(mods & MOD_SHIFT)

    def _on_mouse_button(self, window, button, action, mods) -> None:
        glfw = self.glfw
        self.shift_down = bool(mods & MOD_SHIFT)
        x, y = glfw.get_cursor_pos(self.window)
        sc = self._fb_scale()
        fx, fy = x * sc, y * sc
        if action == glfw.PRESS:
            hit = self.renderer.hit_test(fx, fy)
            if hit is not None:
                self._click(hit, fx)
                return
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

    def _click(self, hit: UIRect, fx: float) -> None:
        sim = self.sim
        if hit.kind == "scenario":
            self.pending_scenario = (SCENARIOS[hit.value], self.settings.auto_demo)
        elif hit.kind == "rover":
            sim.fleet.select(hit.value)
        elif hit.kind == "auto":
            if sim.scenario == "wander":
                sim.fleet.brake("AUTO")
            else:  # restart the deterministic scripted maneuver from reset
                self.pending_scenario = (sim.scenario, True)
        elif hit.kind == "visor":
            sim.toggle_visor()
        elif hit.kind == "delay":
            sim.toggle_delay()
        elif hit.kind == "trial":
            sim.toggle_trial()
        elif hit.kind == "rollout":
            sim.toggle_recording()
        elif hit.kind == "rays":
            sim.toggle_rays()
        elif hit.kind == "hook":
            sim.toggle_latch()
        elif hit.kind == "slider_track":
            self.dragging_slider = True
            self._slider_set(fx)

    def _slider_set(self, fx: float) -> None:
        track = next((w for w in self.renderer.widgets if w.kind == "slider_track"), None)
        if track is None:
            return
        t = float(np.clip((fx - track.x) / max(track.w, 1.0), 0.0, 1.0))
        self.sim.fleet.set_latency(LATENCY_MIN + t * (LATENCY_MAX - LATENCY_MIN))

    def _on_cursor(self, window, xpos, ypos) -> None:
        dx, dy = xpos - self.last_x, ypos - self.last_y
        self.last_x, self.last_y = xpos, ypos
        if self.dragging_slider:
            self._slider_set(xpos * self._fb_scale())
            return
        cam = self.renderer.cam
        orbit = (self.button_left and not self.shift_down) or self.button_right
        pan = self.button_middle or (self.button_left and self.shift_down)
        if orbit:
            cam.azimuth -= 0.25 * dx
            cam.elevation = float(np.clip(cam.elevation - 0.25 * dy, -89.0, 89.0))
        elif pan:
            scale = cam.distance * 0.0018
            az = math.radians(cam.azimuth)
            right = np.array([math.sin(az), -math.cos(az), 0.0])
            fwd = np.array([math.cos(az), math.sin(az), 0.0])
            cam.lookat -= right * dx * scale
            cam.lookat += fwd * dy * scale

    def _on_scroll(self, window, xoff, yoff) -> None:
        cam = self.renderer.cam
        cam.distance = float(np.clip(cam.distance * (1.0 - 0.08 * yoff), 2.0, 160.0))

    # --- main loop ------------------------------------------------------------

    def run(self) -> None:
        glfw = self.glfw
        last_log = time.time()
        while self._running and not glfw.window_should_close(self.window):
            t_start = time.time()
            if self.pending_scenario is not None:
                name, demo = self.pending_scenario
                self.pending_scenario = None
                self._build(name, demo)
            self.sim.step_frame(self.operator_input())
            self.renderer.set_ui_scale(self._ui_scale())
            fb_w, fb_h = glfw.get_framebuffer_size(self.window)
            if fb_w > 0 and fb_h > 0:
                self.renderer.render(fb_w, fb_h)
                glfw.swap_buffers(self.window)
            glfw.poll_events()
            elapsed = time.time() - t_start
            if elapsed < FRAME_DT:
                time.sleep(FRAME_DT - elapsed)
            now = time.time()
            if now - last_log > 2.5:
                sel = self.sim.selected
                print(
                    f"[VISOR] {self.sim.scenario} t={self.sim.time:6.1f}s rover={sel.index + 1} "
                    f"mode={sel.cmd.mode:6s} speed={sel.speed:.2f} latency={self.sim.fleet.latency_s:.2f}s "
                    f"{'VISOR' if self.sim.visor_on else 'BASELINE'} delay={self.sim.delay_mode}"
                )
                last_log = now
        self.sim.close()
        self.renderer.free()
        glfw.destroy_window(self.window)
        glfw.terminate()


# ---------------------------------------------------------------------------
# Headless smoke test
# ---------------------------------------------------------------------------

def run_headless_smoke(settings: SimSettings, steps: int, record: bool, log_trial: bool) -> int:
    """Run ``steps`` control frames (20 ms each) without any window."""
    sim = VisorSim(settings)
    g = np.array(sim.model.opt.gravity)
    ok = True
    if not np.allclose(g, LUNAR_GRAVITY):
        print(f"[SMOKE] FAIL gravity {g} != {LUNAR_GRAVITY}")
        ok = False
    if record:
        sim.start_recording()
    if log_trial:
        sim.start_trial()
    stats: Dict[str, List[float]] = collections.defaultdict(list)
    imu_t01 = None
    t_wall = time.time()
    for i in range(steps):
        sim.step_frame(OperatorInput())
        if imu_t01 is None and sim.time >= 0.1 - 1e-9:
            imu_t01 = sim.telemetry_row()["imu_az"]
        stats["overlay_ms"].append(sim.overlay_ms)
        if sim.crane is not None and not sim.overlay["crane"]["resting"]:
            stats["pendulum_ms"].append(sim.pendulum_ms)
        if not (np.all(np.isfinite(sim.data.qpos)) and np.all(np.isfinite(sim.data.qvel))):
            print(f"[SMOKE] FAIL non-finite state at frame {i} (t={sim.time:.3f}s)")
            ok = False
            break
        sel = sim.selected
        stats["speed"].append(sel.speed)
        stats["current"].append(sim.motors[sim.fleet.selected].current)
        stats["temp"].append(sim.motors[sim.fleet.selected].temp)
        stats["qvel_max"].append(float(np.max(np.abs(sim.data.qvel))))
        if sim.trailer is not None:
            stats["docked_t"].append((sim.time, sim.trailer.docked))
            stats["hitch_deg"].append(math.degrees(sim.trailer.psi))
            stats["hitch_pitch_deg"].append(math.degrees(sim.trailer.pitch))
        if sim.crane is not None:
            c = sim.crane
            stats["sway_deg"].append(math.degrees(math.hypot(*c.sway)))
            stats["tension"].append(c.tension)
            stats["cable"].append(c.cable)
            stats["payload_z"].append(c.payload_pos[2])
            stats["hoist_current"].append(c.hoist_motor.current)
            stats["boom_yaw_deg"].append(math.degrees(c.boom_yaw))
            if sim.time > 2.0:
                stats["tension_settled"].append(c.tension)
    wall = time.time() - t_wall
    trial_row = sim.stop_trial() if log_trial else None
    rec_path, rec_rows = (sim.recorder.path, sim.recorder.rows) if sim.recorder else (None, 0)
    sim.stop_recording()

    print("=" * 72)
    print(f"[SMOKE] scenario={sim.scenario} frames={steps} sim_t={sim.time:.2f}s wall={wall:.1f}s "
          f"({sim.time / max(wall, 1e-9):.1f}x realtime)")
    print(f"[SMOKE] gravity={tuple(round(float(v), 3) for v in g)}  finite={'OK' if ok else 'FAIL'}  "
          f"forecaster={sim.forecaster.note}")

    def rng_(name, fmt="{:.3f}"):
        a = np.asarray(stats[name])
        if a.size == 0:
            return "n/a"
        return f"min {fmt.format(a.min())}  max {fmt.format(a.max())}  mean {fmt.format(a.mean())}"

    imu_ok = imu_t01 is not None and abs(imu_t01 - G_LUNAR) < 0.25
    print(f"[SMOKE] imu_az @ t=0.1 s    : {imu_t01 if imu_t01 is not None else float('nan'):.3f} m/s^2 "
          f"(expect ~{G_LUNAR}) {'OK' if imu_ok else 'FAIL'}")
    ok = ok and imu_ok
    print(f"[SMOKE] overlay compute ms  : {rng_('overlay_ms')}")
    print(f"[SMOKE] bridge              : {settings.bridge} -> {type(sim.bridge).__name__} "
          f"{sim.bridge.get_comms_status(sim.time).get('bridge', '')}")
    print(f"[SMOKE] rover speed m/s     : {rng_('speed')}")
    print(f"[SMOKE] |qvel| max          : {max(stats['qvel_max']) if stats['qvel_max'] else 0:.3f}")
    print(f"[SMOKE] drive current A     : {rng_('current')}")
    print(f"[SMOKE] drive temp C        : {rng_('temp')}")
    if sim.trailer is not None:
        h = np.abs(stats["hitch_deg"])
        print(f"[SMOKE] hitch angle deg     : {rng_('hitch_deg', '{:+.2f}')}  max|.| {h.max():.2f}")
        print(f"[SMOKE] hitch pitch deg     : {rng_('hitch_pitch_deg', '{:+.2f}')}")
        tr = sim.trailer
        print(f"[SMOKE] trailer final xy    : ({tr.center[0]:+.2f}, {tr.center[1]:+.2f})")
        print(f"[SMOKE] docking final       : gap {tr.dock_gap:.3f} m  lat {tr.dock_lat:+.3f} m  "
              f"yaw {math.degrees(tr.dock_yaw):+.2f} deg  docked={tr.docked} "
              f"(tol |lat|<{DOCK_LAT_TOL} m, |yaw|<{DOCK_YAW_TOL_DEG} deg)")
        if settings.auto_demo and sim.time >= 17.0:
            first = next((t for t, d in stats["docked_t"] if d), None)
            print(f"[SMOKE] docking reached     : {'t=%.2f s' % first if first is not None else 'NO'}")
            ok = ok and first is not None
    if sim.crane is not None:
        print(f"[SMOKE] sway deg            : {rng_('sway_deg')}")
        print(f"[SMOKE] hoist tension N     : {rng_('tension', '{:.1f}')}")
        print(f"[SMOKE] tension (t>2s) N    : {rng_('tension_settled', '{:.1f}')}  "
              f"(static m*g = {PAYLOAD_MASS * G_LUNAR:.1f})")
        print(f"[SMOKE] cable length m      : {rng_('cable')}")
        print(f"[SMOKE] payload z m         : {rng_('payload_z')}")
        print(f"[SMOKE] hoist current A     : {rng_('hoist_current')}")
        print(f"[SMOKE] boom yaw deg        : {rng_('boom_yaw_deg', '{:+.1f}')}")
        c = sim.crane
        print(f"[SMOKE] pendulum RK4 ms     : {rng_('pendulum_ms')}  (budget < 0.5 ms)")
        print(f"[SMOKE] offload events      : liftoff {c.liftoff_t}  touchdown {c.touchdown_t} "
              f"(vz {c.touchdown_vz:+.3f} m/s, bed-local {np.round(c.touchdown_local, 3).tolist()})  "
              f"release {c.release_t}  max sway {c.max_sway_deg:.1f} deg  on_bed={c.payload_on_bed} "
              f"latched={c.latched}")
        if settings.auto_demo and sim.time >= 18.0:
            seq_ok = (c.liftoff_t is not None and c.touchdown_t is not None and c.release_t is not None
                      and c.liftoff_t < c.touchdown_t < c.release_t and c.payload_on_bed and not c.latched
                      and abs(c.touchdown_local[0]) <= CHOCK_SAFE[0] and abs(c.touchdown_local[1]) <= CHOCK_SAFE[1])
            print(f"[SMOKE] lift->sway->touchdown->release: {'OK' if seq_ok else 'FAIL'}")
            ok = ok and seq_ok
    if trial_row is not None:
        print(f"[SMOKE] trial row           : {trial_row}")
        print(f"[SMOKE] trials.csv          : {sim.last_trial_path}")

    schema_roll, schema_trial = parse_schema_columns()
    hdr_ok = schema_roll == ROLLOUT_COLUMNS
    print(f"[SMOKE] SCHEMA 2.1-2.3 cols : {len(schema_roll)} parsed, match={'OK' if hdr_ok else 'FAIL'}")
    tri_ok = schema_trial == TRIAL_COLUMNS
    print(f"[SMOKE] SCHEMA 4 trial cols : {len(schema_trial)} parsed, match={'OK' if tri_ok else 'FAIL'}")
    ok = ok and hdr_ok and tri_ok
    if rec_path is not None:
        with rec_path.open(newline="") as fh:
            rows = list(csv.reader(fh))
        file_hdr_ok = rows[0] == schema_roll
        arr = np.array(rows[1:], dtype=np.float64)
        dts = np.diff(arr[:, 0])
        nondeg = [c for j, c in enumerate(rows[0]) if np.ptp(arr[:, j]) > 1e-9]
        print(f"[SMOKE] rollout CSV         : {rec_path} rows={rec_rows} header={'OK' if file_hdr_ok else 'FAIL'}")
        print(f"[SMOKE] sample dt           : min {dts.min():.4f} max {dts.max():.4f} s")
        print(f"[SMOKE] non-degenerate cols : {len(nondeg)}/{len(rows[0])}")
        ok = ok and file_hdr_ok and bool(np.all(np.isfinite(arr)))
    print(f"[SMOKE] RESULT: {'PASS' if ok else 'FAIL'}")
    print("=" * 72)
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Offscreen screenshot capture (pure-Python PNG writer, no Pillow)
# ---------------------------------------------------------------------------

def write_png(path: Path, rgb: np.ndarray) -> None:
    """Minimal RGB8 PNG encoder using zlib + struct (top-down rows)."""
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), rgb.reshape(h, w * 3)], axis=1)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
           + chunk(b"IEND", b""))
    path.write_bytes(png)


@dataclass
class Shot:
    fname: str
    scenario: str
    visor: bool = True
    view: str = "fwd"
    t: float = 6.0
    ui: float = 1.0
    hud: str = "full"
    pip: bool = True
    cam: Optional[Tuple[Tuple[float, float, float], float, float, float]] = None  # lookat, dist, az, el


SHOTS = [
    Shot("01_wander_visor.png", "wander", True, "fwd", 6.0),
    Shot("02_trailer_visor_overview.png", "trailer", True, "fwd", 10.5),
    Shot("03_trailer_baseline.png", "trailer", False, "fwd", 10.5),
    Shot("04_trailer_visor_rear_cam.png", "trailer", True, "rear", 10.5),
    Shot("05_crane_visor.png", "crane", True, "fwd", 6.5),
    Shot("06_crane_baseline.png", "crane", False, "fwd", 6.5),
    Shot("07_trailer_visor_hidpi150.png", "trailer", True, "rear", 10.5, 1.5),
    Shot("08_trailer_docked_visor.png", "trailer", True, "rear", 17.0),
    Shot("09_crane_touchdown_visor.png", "crane", True, "fwd", 15.8),
]


class HiddenGL:
    """Hidden GLFW window providing the OpenGL context for offscreen capture."""

    def __init__(self, width: int, height: int):
        from mujoco.glfw import glfw
        self.glfw = glfw
        if not glfw.init():
            raise RuntimeError("GLFW init failed")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        self.window = glfw.create_window(width, height, "VISOR capture", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("could not create hidden GLFW window")
        glfw.make_context_current(self.window)

    def close(self) -> None:
        self.glfw.destroy_window(self.window)
        self.glfw.terminate()


def read_rgb(rend: "VisorRenderer", width: int, height: int) -> np.ndarray:
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    mujoco.mjr_readPixels(rgb, None, mujoco.MjrRect(0, 0, width, height), rend.ctx)
    return np.flipud(rgb)


def run_until(sim: VisorSim, t: float) -> None:
    while sim.time < t - 1e-9:
        sim.step_frame(OperatorInput())


def _apply_cam(rend: "VisorRenderer", cam) -> None:
    if cam is None:
        return
    lookat, dist, az, el = cam
    rend.cam.lookat[:] = lookat
    rend.cam.distance, rend.cam.azimuth, rend.cam.elevation = dist, az, el


def capture_screenshots(out_dir: Path, base: SimSettings, width: int = WINDOW_W, height: int = WINDOW_H) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        gl = HiddenGL(width, height)
    except RuntimeError as exc:
        print(f"[CAPTURE] {exc}")
        return 1
    sims: Dict[str, VisorSim] = {}
    try:
        for shot in sorted(SHOTS, key=lambda s: (s.scenario, s.t)):
            sim = sims.get(shot.scenario)
            if sim is None or sim.time > shot.t + 1e-6:
                if sim is not None:
                    sim.close()
                st = SimSettings(**{**base.__dict__, "scenario": shot.scenario, "auto_demo": True})
                sim = sims[shot.scenario] = VisorSim(st)
            run_until(sim, shot.t)
            sim.visor_on = shot.visor
            rend = VisorRenderer(sim, shot.ui)
            rend.pilot_view, rend.hud_mode, rend.show_pip = shot.view, shot.hud, shot.pip
            _apply_cam(rend, shot.cam)
            rend.render(width, height, offscreen=True)
            rgb = read_rgb(rend, width, height)
            write_png(out_dir / shot.fname, rgb)
            print(f"[CAPTURE] {shot.fname}: t={sim.time:.1f}s visor={shot.visor} view={shot.view} "
                  f"ui={shot.ui}{_capture_extra(sim)} mean_px={rgb.mean():.1f}")
            rend.free()
    finally:
        for s in sims.values():
            s.close()
        gl.close()
    return 0


def _capture_extra(sim: VisorSim) -> str:
    if sim.trailer is not None:
        tr = sim.trailer
        dk = sim.overlay.get("dock", {})
        return (f" hitch={math.degrees(tr.psi):+.1f}deg gap={tr.dock_gap:.2f} lat={tr.dock_lat:+.2f} "
                f"gate={['G', 'A', 'R'][int(dk.get('status', 0))]} docked={tr.docked}")
    if sim.crane is not None:
        c = sim.crane
        return (f" sway={math.degrees(math.hypot(*c.sway)):.1f}deg T={c.tension:.0f}N "
                f"fit={sim.overlay['crane']['status']:.0f} latched={c.latched} phase='{sim.demo_phase}'")
    return ""


# --- video encoding (ffmpeg pipe -> imageio / cv2 -> pure-NumPy GIF) ----------------

def find_ffmpeg() -> Optional[str]:
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # optional: imageio-ffmpeg ships a static binary (no PATH needed)
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def write_gif(path: Path, frames: Sequence[np.ndarray], fps: float) -> None:
    """
    Pure-NumPy animated GIF writer (no Pillow): fixed 6x7x6 colour cube and
    'uncompressed' LZW (9-bit literal codes + periodic CLEAR), fully vectorized.
    """
    lv_r, lv_g, lv_b = 6, 7, 6
    pal = np.zeros((256, 3), dtype=np.uint8)
    idx = 0
    for r in range(lv_r):
        for g in range(lv_g):
            for b in range(lv_b):
                pal[idx] = (r * 255 // (lv_r - 1), g * 255 // (lv_g - 1), b * 255 // (lv_b - 1))
                idx += 1
    h, w, _ = frames[0].shape
    delay = max(2, int(round(100.0 / fps)))
    out = bytearray(b"GIF89a" + struct.pack("<HHBBB", w, h, 0xF7, 0, 0) + pal.tobytes())
    out += b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"  # loop forever
    for f in frames:
        q = ((f[..., 0].astype(np.uint16) * (lv_r - 1) + 127) // 255 * (lv_g * lv_b)
             + (f[..., 1].astype(np.uint16) * (lv_g - 1) + 127) // 255 * lv_b
             + (f[..., 2].astype(np.uint16) * (lv_b - 1) + 127) // 255).reshape(-1)
        chunk = 250
        n = len(q)
        nblk = (n + chunk - 1) // chunk
        codes = np.full(nblk * (chunk + 1) + 1, 256, dtype=np.uint16)
        body = np.full(nblk * chunk, 0xFFFF, dtype=np.uint16)
        body[:n] = q
        codes[: nblk * (chunk + 1)].reshape(nblk, chunk + 1)[:, 1:] = body.reshape(nblk, chunk)
        codes = codes[codes != 0xFFFF]
        codes = np.append(codes, 257)  # EOI
        bits = ((codes[:, None] >> np.arange(9, dtype=np.uint16)) & 1).astype(np.uint8).reshape(-1)
        data = np.packbits(bits, bitorder="little").tobytes()
        out += b"\x21\xf9\x04\x04" + struct.pack("<H", delay) + b"\x00\x00"
        out += b"\x2c" + struct.pack("<HHHHB", 0, 0, w, h, 0) + b"\x08"
        for i in range(0, len(data), 255):
            blk = data[i:i + 255]
            out += bytes([len(blk)]) + blk
        out += b"\x00"
    out += b"\x3b"
    path.write_bytes(bytes(out))


class VideoWriter:
    """Pipes RGB24 frames to ffmpeg (libx264 / yuv420p / +faststart); falls back cleanly."""

    def __init__(self, path: Path, width: int, height: int, fps: float):
        self.path = Path(path)
        self.w, self.h, self.fps = width, height, fps
        self.proc = None
        self.cv = None
        self.gif_frames: List[np.ndarray] = []
        self.backend = "gif"
        self.n = 0
        exe = find_ffmpeg()
        if exe:
            import subprocess
            cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(self.path.with_suffix(".mp4"))]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                self.backend = "ffmpeg"
                self.path = self.path.with_suffix(".mp4")
                return
            except OSError:
                self.proc = None
        try:  # optional OpenCV
            import cv2  # type: ignore
            self.cv = cv2.VideoWriter(str(self.path.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"),
                                      fps, (width, height))
            if self.cv.isOpened():
                self.backend = "cv2"
                self.path = self.path.with_suffix(".mp4")
                return
            self.cv = None
        except Exception:
            self.cv = None
        self.path = self.path.with_suffix(".gif")

    def write(self, rgb: np.ndarray) -> None:
        self.n += 1
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        elif self.cv is not None:
            self.cv.write(np.ascontiguousarray(rgb[..., ::-1]))
        elif self.n % 2 == 1:  # GIF fallback: half-res @ fps/2
            self.gif_frames.append(rgb[::2, ::2].copy())

    def close(self) -> Path:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.cv is not None:
            self.cv.release()
        elif self.gif_frames:
            write_gif(self.path, self.gif_frames, self.fps / 2.0)
        return self.path


def write_storyboard(path: Path, panels: Sequence[np.ndarray], gap: int = 8) -> None:
    """Contact sheet: panels downscaled 2x and laid out left -> right."""
    small = [p[::2, ::2] for p in panels]
    h = max(s.shape[0] for s in small)
    w = sum(s.shape[1] for s in small) + gap * (len(small) + 1)
    sheet = np.full((h + 2 * gap, w, 3), 18, dtype=np.uint8)
    x = gap
    for s in small:
        sheet[gap:gap + s.shape[0], x:x + s.shape[1]] = s
        x += s.shape[1] + gap
    write_png(path, sheet)


@dataclass
class VideoSpec:
    name: str
    scenario: str
    t0: float
    duration: float
    board: Tuple[float, float, float]          # storyboard times (start, mid, end)
    cam: Optional[Tuple[Tuple[float, float, float], float, float, float]] = None
    follow: bool = False
    rear_cam_at: Optional[float] = None
    split: bool = False


VIDEOS = [
    VideoSpec("01_wander_visor", "wander", 0.0, 8.0, (0.2, 4.0, 7.9), follow=True,
              cam=((0.0, 0.0, 1.5), 15.0, 120.0, -32.0)),
    VideoSpec("02_trailer_docking_visor", "trailer", 0.0, 17.0, (1.0, 7.5, 16.9), rear_cam_at=8.0),
    VideoSpec("03_crane_offload_visor", "crane", 0.0, 18.5, (1.8, 6.5, 16.9)),
    VideoSpec("04_crane_baseline_vs_visor_split", "crane", 3.0, 10.0, (3.2, 7.5, 12.9), split=True,
              cam=((1.4, -0.9, TB_BASE + 1.6), 10.5, 62.0, -18.0)),
]


def capture_videos(out_dir: Path, base: SimSettings, width: int = 1280, height: int = 720,
                   fps: float = 20.0, only: Optional[Sequence[str]] = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        gl = HiddenGL(width, height)
    except RuntimeError as exc:
        print(f"[VIDEO] {exc}")
        return 1
    try:
        for spec in VIDEOS:
            if only and not any(o in spec.name for o in only):
                continue
            t_wall = time.time()
            st = SimSettings(**{**base.__dict__, "scenario": spec.scenario, "auto_demo": True})
            sim = VisorSim(st)
            run_until(sim, spec.t0)
            rend = VisorRenderer(sim, 1.0)
            rend.hud_mode = "compact"
            rend.show_pip = not spec.split
            _apply_cam(rend, spec.cam)
            if spec.follow:
                rend.cam.follow = True
                rend.cam.lookat[:] = sim.selected.pos
            writer = VideoWriter(out_dir / spec.name, width, height, fps)
            board_t = list(spec.board)
            panels: List[np.ndarray] = []
            n_frames = int(round(spec.duration * fps))
            for k in range(n_frames):
                run_until(sim, spec.t0 + k / fps)
                if spec.rear_cam_at is not None:
                    rend.pilot_view = "rear" if sim.time >= spec.rear_cam_at else "fwd"
                if spec.split:
                    half = width // 2
                    for i, on in enumerate((False, True)):
                        sim.visor_on = on
                        rend.render(width, height, offscreen=True,
                                    viewport=mujoco.MjrRect(i * half, 0, half, height))
                    mujoco.mjr_rectangle(mujoco.MjrRect(half - 2, 0, 4, height), 0.9, 0.9, 0.9, 1.0)
                else:
                    sim.visor_on = True
                    rend.render(width, height, offscreen=True)
                rgb = read_rgb(rend, width, height)
                writer.write(rgb)
                if board_t and sim.time >= board_t[0] - 1e-6:
                    panels.append(rgb.copy())
                    board_t.pop(0)
            if board_t:
                panels.append(rgb.copy())
            path = writer.close()
            write_storyboard(out_dir / f"{spec.name}_storyboard.png", panels[:3])
            print(f"[VIDEO] {path.name}: {n_frames} frames @ {fps:g} fps = {n_frames / fps:.1f} s "
                  f"({writer.backend}, {width}x{height}) t={spec.t0:.1f}-{sim.time:.1f}s"
                  f"{_capture_extra(sim)} wall={time.time() - t_wall:.0f}s")
            rend.free()
            sim.close()
    finally:
        gl.close()
    return 0


PAPER_SHOTS = [
    Shot("fig_trailer_scurve_visor.png", "trailer", True, "fwd", 10.5, hud="compact", pip=False),
    Shot("fig_trailer_scurve_baseline.png", "trailer", False, "fwd", 10.5, hud="compact", pip=False),
    Shot("fig_trailer_docked_visor.png", "trailer", True, "fwd", 17.0, hud="compact", pip=False,
         cam=((-8.6, 0.0, TA_BASE + 0.8), 7.5, 215.0, -24.0)),
    Shot("fig_crane_sway_visor.png", "crane", True, "fwd", 6.5, hud="compact", pip=False),
    Shot("fig_crane_sway_baseline.png", "crane", False, "fwd", 6.5, hud="compact", pip=False),
    Shot("fig_crane_touchdown_visor.png", "crane", True, "fwd", 15.6, hud="compact", pip=False,
         cam=((1.8, -0.3, TB_BASE + 1.3), 7.0, 62.0, -24.0)),
    Shot("fig_wander_visor.png", "wander", True, "fwd", 6.0, hud="compact", pip=False),
]


def capture_paper_figures(out_dir: Path, base: SimSettings, hud: bool = True,
                          width: int = 1920, height: int = 1080) -> int:
    """Clean high-contrast SpaceOps 2027 figure captures (no PiP; compact or no HUD)."""
    global SHOTS
    shots = [Shot(**{**s.__dict__, "hud": "compact" if hud else "none"}) for s in PAPER_SHOTS]
    saved, SHOTS = SHOTS, shots
    try:
        return capture_screenshots(out_dir, base, width, height)
    finally:
        SHOTS = saved


# ---------------------------------------------------------------------------
# Skid-steer calibration helper
# ---------------------------------------------------------------------------

def run_calibration() -> int:
    """Measure achieved v / wz for fixed wheel commands (sets SKID_KV / SKID_KW)."""
    for label, l, r in (("straight", 5.0, 5.0), ("spin", -3.0, 3.0), ("arc", 3.0, 5.0)):
        sim = VisorSim(SimSettings(scenario="crane"))
        rover = sim.selected
        rover.cmd.mode = "MANUAL"
        vs, ws = [], []
        for i in range(400):
            rover.cmd.left, rover.cmd.right = l, r
            sim.fleet.write_controls(sim.data)
            for _ in range(SUBSTEPS):
                mujoco.mj_step(sim.model, sim.data)
            sim._post_frame()
            if i > 100:
                vs.append(rover.v_body)
                ws.append((rover.mat @ sim.data.qvel[rover.qvel_adr + 3 : rover.qvel_adr + 6])[2])
        iv = WHEEL_R * 0.5 * (l + r)
        iw = WHEEL_R * (r - l) / (2 * HALF_TRACK)
        print(f"[CAL] {label:8s} v={np.mean(vs):+.3f} (ideal {iv:+.3f})  wz={np.mean(ws):+.3f} (ideal {iw:+.3f})")
    return 0


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VISOR Phase 1 MuJoCo testbed (SpaceOps 2027)")
    p.add_argument("--scenario", choices=SCENARIOS, default="wander")
    p.add_argument("--operator-id", default="op01")
    p.add_argument("--latency", type=float, default=LATENCY_DEFAULT, help="initial RTT seconds (0-8)")
    p.add_argument("--mode", choices=("visor", "baseline"), default="visor")
    p.add_argument("--delay", choices=("preview", "sim"), default="preview")
    p.add_argument("--auto-demo", action="store_true", help="run the deterministic scripted maneuver")
    p.add_argument("--record-rollout", action="store_true", help="log 10 Hz SCHEMA.md telemetry CSV")
    p.add_argument("--headless-smoke", type=int, metavar="STEPS", default=0,
                   help="run STEPS 20 ms control frames without a window")
    p.add_argument("--log-trial", action="store_true", help="(headless) log one trial row for the run")
    p.add_argument("--capture-screenshots", metavar="OUT_DIR", default=None)
    p.add_argument("--capture-videos", metavar="OUT_DIR", default=None,
                   help="render 1280x720 @ 20 FPS verification videos + storyboard PNGs")
    p.add_argument("--video-only", nargs="*", default=None, metavar="NAME",
                   help="(with --capture-videos) render only videos whose name contains NAME")
    p.add_argument("--paper-figures", metavar="OUT_DIR", default=None,
                   help="clean 1920x1080 SpaceOps 2027 figure captures (compact HUD, no PiP)")
    p.add_argument("--paper-no-hud", action="store_true", help="(with --paper-figures) omit the compact HUD")
    p.add_argument("--bridge", choices=("none", "ros2", "stp"), default="none",
                   help="optional external bridge (default none: zero extra dependencies)")
    p.add_argument("--bridge-endpoint", default=None, metavar="HOST:PORT",
                   help="(stp) JSON/UDP endpoint; omitted = dry-run (no sockets)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", default=None, help="optional forecasting/ checkpoint for VISORPredictor")
    p.add_argument("--calibrate", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    settings = SimSettings(
        scenario=args.scenario,
        seed=args.seed,
        latency_s=float(np.clip(args.latency, LATENCY_MIN, LATENCY_MAX)),
        visor_on=args.mode == "visor",
        delay_mode=args.delay.upper(),
        auto_demo=args.auto_demo,
        operator_id=args.operator_id,
        checkpoint=args.checkpoint,
        bridge=args.bridge,
        bridge_endpoint=args.bridge_endpoint,
        texture=not args.headless_smoke,  # albedo is render-only; skip it for physics smoke runs
    )
    if args.calibrate:
        return run_calibration()
    if args.headless_smoke > 0:
        return run_headless_smoke(settings, args.headless_smoke, args.record_rollout, args.log_trial)
    rc = 0
    if args.capture_screenshots:
        rc |= capture_screenshots(Path(args.capture_screenshots), settings)
    if args.capture_videos:
        rc |= capture_videos(Path(args.capture_videos), settings, only=args.video_only)
    if args.paper_figures:
        rc |= capture_paper_figures(Path(args.paper_figures), settings, hud=not args.paper_no_hud)
    if args.capture_screenshots or args.capture_videos or args.paper_figures:
        return rc

    print("=" * 68)
    print(" VISOR - Visual Intelligence and Spatial Overlays for Robotic-control")
    print(" Lunar South Pole Phase 1 Prototype  |  SpaceOps 2027")
    print("=" * 68)
    moonbot = discover_moonbot_xmls(MOONBOT_DIR)
    if moonbot:
        print(f" MoonBot XML candidates detected ({len(moonbot)}); procedural fleet active.")
    print(f" Scenario: {args.scenario}  |  mode={args.mode}  delay={args.delay}  RTT={settings.latency_s:.2f}s")
    print(" Keys: F1-F3 scenario | WASD | B visor | T delay | X rays | L trial | G rec | V cam | E hook | [/] RTT")
    print("-" * 68)
    app = VisorApp(settings, record=args.record_rollout)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
