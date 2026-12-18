"""
VISOR constants, SCHEMA column orders, GLFW key codes, and small math helpers.

Importing this module must never pull in ``mujoco`` or ``glfw`` so Space Teams
PRO / SpaceTeamsROS Python tools can share the same numbers in January.
"""

from __future__ import annotations

import math
from enum import Enum
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
MOONBOT_DIR = ROOT / "assets" / "moonbot"
SCHEMA_PATH = ROOT / "SCHEMA.md"
DATA_DIR = ROOT / "data"
TRIALS_CSV = DATA_DIR / "trials" / "trials.csv"
ROLLOUT_DIR = DATA_DIR / "rollouts"

LUNAR_GRAVITY = (0.0, 0.0, -1.62)
G_LUNAR = 1.62
N_ROVERS_DEFAULT = 3

SCENARIOS = ("wander", "trailer", "crane", "colony")
SCENARIO_ALIASES = {"swarm": "colony"}   # --scenario swarm == --scenario colony
SCENARIO_BUTTONS = {
    "wander": "Wander",
    "trailer": "Scen A: Trailer",
    "crane": "Scen B: Crane",
    "colony": "Scen C: Colony",
}
SCENARIO_TITLES = {
    "wander": "Wander - 3-rover patrol",
    "trailer": "A - Trailer backing",
    "crane": "B - Crane offload",
    "colony": "C - Colony swarm build",
}


def canonical_scenario(name: str) -> str:
    """Resolve CLI aliases (``swarm`` -> ``colony``)."""
    return SCENARIO_ALIASES.get(name, name)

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
KEY_F4 = 293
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


# South-pole lighting (Artemis raking sun)
SUN_ELEV_DEG = 5.0
SUN_TRAVEL_AZ_DEG = 160.0

# Scenario A layout (world meters)
TA_BASE = 0.90
TA_PAD_C = (-6.2, 0.0)
TA_PAD_HALF = 3.7
TA_SPAWN = (-0.2, 1.10, 0.0)
TA_DOCK_FACE_X = -9.55
TA_DOCK_Y = 0.0
TA_DOCK_Z = 0.775
TA_DOCK_TRAILER_X = TA_DOCK_FACE_X + 0.06 + TRAILER_HATCH_OFF
TA_HUB_C = (-11.65, 0.0)
TA_HUB_R = 1.25
TA_BAY_C = (TA_DOCK_TRAILER_X + 0.05, 0.0)
TA_BAY_HALF = (1.15, 0.95)

# Scenario B layout
TB_BASE = 0.90
TRAILER_DEMO_PERIOD = 36.0

# ---------------------------------------------------------------------------
# Scenario C - multi-robot colony expansion swarm (world m, +x east, +y north)
# ---------------------------------------------------------------------------
TC_BASE = 0.90                          # graded Construction Sector B level
TC_SECTOR_C = (0.5, 0.0)                # ~16 m x 16 m work-zone boundary (corner markers)
TC_SECTOR_HALF = 8.0
TC_PAD_C = (0.0, 0.0)                   # Habitat B foundation pad (sintered disc)
TC_PAD_R = 3.6
TC_RING_R = 4.6                         # Habitat B pad boundary ring (clearance metric)
TC_BOULDER_HALF = (1.2, 1.5, 0.9)       # 2.4 x 3.0 x 1.8 m monolith (~3x rover scale)
TC_BOULDER_MASS = 1200.0                # kg (scaled so 1 rover stalls, 4 clear it)
TC_BOULDER_MU = 0.5                     # boulder-regolith sliding friction
TC_SPOIL_C = (8.6, 0.0)                 # spoil zone (boulder destination)
TC_SPOIL_HALF = (2.0, 2.3)
TC_HAB_B_C = (-7.5, 0.0)                # Habitat B expansion module (axis +y)
TC_HAB_B_R = 1.4
TC_HAB_B_HL = 2.4
TC_HAB_A_C = (-14.0, 0.0)               # existing pressurized cluster (west / north-west)
TC_BERM_R = 4.3                         # protective berm crest radius around Habitat B
TC_BERM_SIGMA = 0.65
TC_BERM_H = 0.75                        # crest height when 100 % filled
TC_BERM_ARC_DEG = (8.0, 106.0)          # faces the landing pad (north-east)
TC_LANES_DEG = (24.0, 46.0, 68.0, 90.0)  # grader lanes (push_1 .. push_4)
TC_ROCK_R0 = 7.6                        # staged regolith clusters (radius from Habitat B)
TC_GRADER_R0 = 8.95                     # grader lane start radius
TC_BLADE_STOP_R = 5.25                  # blade front stop radius (rocks seat on the berm toe)
TC_BAY_POSE = (1.0, -11.3, math.pi)     # Charging Hub bay: push_1 docks here (facing west)
TC_SVC_ORU_POSE = (1.55, -12.40, 0.5 * math.pi)  # svc_1 service pose beside the bay
TC_RACK_SLOTS = ((2.30, -11.95), (2.30, -12.50))  # charging rack: [empty slot, fresh ORU]
TC_TRUSS_LEN = 6.4
TC_TRUSS_PIN = 3.1                      # cradle pins at +/- 3.1 m along the truss axis
TC_TRUSS_START = (8.5, -9.0)            # Staging Yard (truss axis along x)
TC_TRUSS_GOAL = (-8.0, -6.2)            # Habitat B solar-wing install site
TC_TRUSS_PATH = ((8.5, -9.0), (3.6, -9.3), (-1.0, -8.2), (-4.9, -6.5), (-8.0, -6.2))
TC_TRUSS_LIFT = 0.30                    # cradle lift stroke (m)
TC_HUB_TERMINAL = (-2.5, -10.8)         # Colony Power Hub cable terminal
TC_PEDESTAL = (-4.0, -3.2)            # Habitat B power receptacle pedestal
TC_SOCKET_DZ = 0.74                     # receptacle height above the pad
TC_CABLE_ROUTE = ((-2.5, -10.18), (-2.5, -6.0), (-2.5, -2.2))  # tug_1 centre path while laying
TC_BEAD_SPACING = 0.55
TC_N_BEADS = 16
TC_SCOUT_CRATER = (10.5, 10.5, 3.4)     # overwatch crater (x, y, rim radius)
TC_SCOUT_OVERWATCH = (8.0, 8.0, 1.25 * math.pi)
TC_LANDING_C = (17.0, 22.0)
TC_FISSION_C = (-22.0, -17.0)
TC_ROVER_NAMES = ("scout_1", "push_1", "push_2", "push_3", "push_4", "tug_1", "svc_1")
TC_ROVER_ROLES = ("scout", "pusher", "pusher", "pusher", "pusher", "tug", "svc")
TC_SPAWNS = (
    (4.2, 3.6, 0.25 * math.pi),          # scout_1
    (-4.3, 0.375, 0.0),                  # push_1 .. push_4 (staged abreast, west of the monolith)
    (-4.3, 1.125, 0.0),
    (-4.3, -0.375, 0.0),
    (-4.3, -1.125, 0.0),
    (12.0, -9.0, math.pi),               # tug_1 (truss rear station, front cradle)
    (5.0, -9.0, math.pi),                # svc_1 (truss front station, rear cradle)
)
TC_ROVER_HALF = (0.55, 0.32)            # compact 1.1 m x 0.64 m utility rovers
TC_WHEEL_R = 0.15
TC_WHEEL_Z = -0.16                      # chassis -> axle (chassis centre 0.31 m above ground)
TC_RIDE_H = TC_WHEEL_R - TC_WHEEL_Z     # chassis centre height above the regolith
TC_PUSH_FMAX = 420.0                    # N traction limit per rover (1 < breakaway < 4)
TC_LAT_FMAX = 650.0                     # N lateral grip limit
TC_YAW_TMAX = 380.0                     # N*m skid-steer yaw torque limit
TC_BATT_WH = 250.0                      # swappable battery ORU (demo-scaled)
TC_BATT_LOW = 0.25
TC_N_PHASES = 6
TC_PHASE_TITLES = (
    "Site Survey & Hazard Mapping",
    "Swarm Boulder Clearing",
    "Hot-Swap Battery ORU Servicing",
    "Protective Habitat Berm",
    "Cooperative Solar Truss Transport",
    "Power Cable & Wing Commissioning",
)
TC_PHASE_SHORT = ("P1 Survey", "P2 Clear", "P3 ORU", "P4 Berm", "P5 Truss", "P6 Cable")
TC_PHASE_TEAMS = (
    "Scout Overwatch", "Swarm Pushers", "ORU Service", "Swarm Graders", "Truss Team", "Cable Team",
)
# Supervisory target groups (Tab cycles groups, then individual rovers)
TC_GROUPS = (
    ("Swarm Pushers", (1, 2, 3, 4)),
    ("ORU Service", (6, 1)),
    ("Truss Team", (5, 6)),
)

# mjr_overlay metrics (fonts 100/150/200)
OVERLAY_LINE_EXTRA = 5
OVERLAY_INSET = 6


class ScenarioId(str, Enum):
    WANDER = "wander"
    TRAILER = "trailer"
    CRANE = "crane"
    COLONY = "colony"


class ControlMode(str, Enum):
    AUTO = "AUTO"
    MANUAL = "MANUAL"
    HOLD = "HOLD"
    DEMO = "DEMO"


class DelayMode(str, Enum):
    PREVIEW = "PREVIEW"
    SIM = "SIM"


class VisorMode(str, Enum):
    VISOR = "VISOR"
    BASELINE = "BASELINE"
