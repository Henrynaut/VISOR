"""
Pure dataclasses shared by the MuJoCo sandbox and future STP tools.

No ``mujoco`` / ``glfw`` imports. Array fields use NumPy so the same structs
can be filled from SCHEMA.md telemetry rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import LATENCY_DEFAULT, RAY_MAX_DIST, SCENARIOS, TC_N_PHASES, canonical_scenario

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
    # Scenario C (colony) only: body-frame drive command + role (None / "" elsewhere)
    vw_cmd: Optional[Tuple[float, float]] = None   # (v m/s, wz rad/s)
    lat_cmd: float = 0.0                           # crab (lateral) m/s
    name: str = ""
    role: str = ""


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


@dataclass
class TrailerState:
    """Scenario A hitch / docking snapshot (simulator-agnostic)."""

    psi: float = 0.0
    pitch: float = 0.0
    center: np.ndarray = field(default_factory=lambda: np.zeros(3))
    hitch: np.ndarray = field(default_factory=lambda: np.zeros(3))
    hatch: np.ndarray = field(default_factory=lambda: np.zeros(3))
    yaw: float = 0.0
    dock_lat: float = 0.0
    dock_yaw: float = 0.0
    dock_gap: float = 99.0
    docked: bool = False


@dataclass
class CraneState:
    """Scenario B boom / payload / hoist snapshot (simulator-agnostic)."""

    boom_yaw: float = 0.0
    boom_pitch: float = 0.0
    cable: float = 2.0
    payload_pos: np.ndarray = field(default_factory=lambda: np.zeros(3))
    sway: np.ndarray = field(default_factory=lambda: np.zeros(2))
    sway_dot: np.ndarray = field(default_factory=lambda: np.zeros(2))
    tension: float = 0.0
    latched: bool = True
    payload_on_bed: bool = False
    payload_on_stage: bool = True
    L_eff: float = 2.0
    r_rel: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.0]))
    v_rel: np.ndarray = field(default_factory=lambda: np.zeros(3))
    tip: np.ndarray = field(default_factory=lambda: np.zeros(3))
    hoist_rate: float = 0.0
    yaw_target: float = 0.0
    pitch_target: float = 0.0
    cmd_slew: float = 0.0
    cmd_luff: float = 0.0
    boom_rate: float = 0.0


@dataclass
class CommsStatus:
    """Snapshot of the emulated Earth-Moon link (published on /visor/comms_status)."""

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


@dataclass
class OverlayBundle:
    """Simulator-agnostic 3D affordance digest produced by AffordancePlanner."""

    rovers: Dict[int, Dict[str, Any]] = field(default_factory=dict)
    trailer: Optional[Dict[str, Any]] = None
    dock: Optional[Dict[str, float]] = None
    crane: Optional[Dict[str, Any]] = None
    colony: Optional[Dict[str, Any]] = None
    n: int = 0
    idx_lat: int = 0
    unc_margin: float = 0.1

    def as_dict(self) -> Dict[str, Any]:
        ov: Dict[str, Any] = {
            "rovers": self.rovers,
            "n": self.n,
            "idx_lat": self.idx_lat,
            "unc_margin": self.unc_margin,
        }
        if self.trailer is not None:
            ov["trailer"] = self.trailer
        if self.dock is not None:
            ov["dock"] = self.dock
        if self.crane is not None:
            ov["crane"] = self.crane
        if self.colony is not None:
            ov["colony"] = self.colony
        return ov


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
    # Space Teams PRO hybrid backend (--bridge stp); all None / defaults = standalone, no sockets
    stp_cmd_port: Optional[int] = None   # bind STP -> MuJoCo reverse channel (None = no reverse channel)
    stp_rate_hz: float = 50.0            # frame stream rate (clamped to 20-50 Hz)
    stp_wait_terrain: bool = False       # block start-up until STP replies terrain_ready
    dem_manifest: Optional[str] = None   # scene manifest JSON whose DEM replaces the procedural terrain
    colony_phase: int = 1                # Scenario C: mission phase (1-6) the world is staged at

    def __post_init__(self) -> None:
        self.scenario = canonical_scenario(self.scenario)
        self.colony_phase = int(min(max(int(self.colony_phase), 1), TC_N_PHASES))
        if self.scenario not in SCENARIOS:
            raise ValueError(f"unknown scenario {self.scenario!r}")
