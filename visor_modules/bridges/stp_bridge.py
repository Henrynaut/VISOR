"""
Space Teams PRO (STP, Unreal Engine 5) hybrid-backend adapter.

Wire contracts (canonical, versioned JSON examples)
---------------------------------------------------
``visor_modules/bridges/schemas/``

    stp_frame_packet.example.json    MuJoCo -> STP  pose / articulation / overlay frame (20-50 Hz)
    stp_scene_manifest.example.json  MuJoCo -> STP  one-shot scene manifest (written by --export-stp-manifest)
    stp_command_packet.example.json  STP -> MuJoCo  reverse command / handshake datagram

Hybrid backend strategy (Phase 2A / 2B)
---------------------------------------
MuJoCo stays the **single physics kernel**: the articulated trailer hitch, the
lander-crane boom + tendon cable + spherical-pendulum payload, wheel / regolith
contact and the Maxon motor model are NOT re-implemented in Unreal Chaos.
``python visor.py --bridge stp --headless-bridge`` runs MuJoCo without a window as
a physics server and streams ``STPFramePacket`` datagrams; Space Teams PRO is the
photorealistic renderer, camera rig and 3D VISOR overlay display. Every synced STP
actor is moved *kinematically* (``SetActorTransform`` each frame, Chaos simulate-physics
disabled, collision query-only) so STP can never disagree with MuJoCo about where
anything is. Both sides load the same terrain: ``--export-stp-manifest`` writes a
float32 ``<scenario>_dem.npy`` (SHA-256 pinned) + ``<scenario>_manifest.json`` that
STP imports as its Landscape and static collision set, or STP exports its own lunar
DEM and MuJoCo loads it with ``terrain.load_external_dem``.

Reverse channel: STP -> MuJoCo UDP JSON (operator ``cmd_vel`` / ``crane_cmd``, VISOR /
BASELINE ``mode``, emulated ``latency_s``, and the ``terrain_ready`` start-up handshake).

Frames and units
----------------
VISOR / SCHEMA.md : right-handed ENU, +X east, +Y north, +Z up, meters, radians, yaw
                    CCW-positive about +Z, quaternions ``wxyz`` (MuJoCo order).
STP wire frame    : ``UE_LH_CM_ZUP`` - left-handed, +X forward, +Y right, +Z up,
                    centimeters, degrees, quaternions ``xyzw`` (Unreal order).

    pos_ue_cm  = [ 100 x, -100 y, 100 z ] + datum_offset_cm      (mirror Y, m -> cm)
    quat_ue    = [ -qx,  qy, -qz, qw ]                           (S = diag(1, -1, 1))

The quaternion map is conjugation by the reflection ``S``: for a rotation matrix R,
``R_ue = S R S``; its vector part flips as ``-S v = (-x, y, -z)``. Both maps are
involutions up to the component re-ordering, so the inverses are exact.
Articulation angles in the packet use the Unreal sign convention (yaw clockwise-
positive seen from above, pitch nose-up-positive) relative to the parent actor.

Legacy helpers (``enu_to_ue``, ``telemetry_to_ue`` ...) and the 10 Hz telemetry
datagrams of the original stub are kept unchanged.

Dependencies: Python stdlib + NumPy only. Never imports ``mujoco`` / ``glfw``.
"""

from __future__ import annotations

import hashlib
import json
import math
import socket
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .base import LatencyCommChannel, SimBridge, schema_row

CM = 100.0

STP_SCHEMA_VERSION = "1.0"
STP_FRAME = "UE_LH_CM_ZUP"        # wire frame of every spatial value in a frame packet
VISOR_FRAME = "VISOR_RH_ENU_M"    # frame of scene-manifest geometry (ENU meters, wxyz)
STP_DEFAULT_HOST = "127.0.0.1"
STP_DEFAULT_PORT = 15000          # MuJoCo -> STP frames
STP_DEFAULT_CMD_PORT = 15001      # STP -> MuJoCo commands (MuJoCo binds this)
STP_RATE_RANGE_HZ = (20.0, 50.0)  # frame streaming rate (50 Hz = every 20 ms control frame)
STP_STATUS_NAMES = ("GREEN", "AMBER", "RED")
# Hard limits applied to reverse-channel commands (SI units) so a bad STP node can't over-drive the sim.
CMD_LIMITS = {"v": 1.0, "w": 0.6, "slew": 0.35, "luff": 0.12, "hoist": 0.45}

Vec3 = Union[Sequence[float], np.ndarray]


# ---------------------------------------------------------------------------
# Verified coordinate / unit transforms:  VISOR RH ENU (m, wxyz)  <->  UE LH cm Z-up (xyzw)
# ---------------------------------------------------------------------------

def visor_pos_to_ue_cm(pos_m: Vec3, datum_offset_cm: Vec3 = (0.0, 0.0, 0.0)) -> np.ndarray:
    """ENU meters -> Unreal centimeters: ``[x*100, -y*100, z*100] + datum_offset_cm``."""
    p = np.asarray(pos_m, dtype=np.float64)
    return np.array([p[0] * CM, -p[1] * CM, p[2] * CM]) + np.asarray(datum_offset_cm, dtype=np.float64)


def ue_cm_to_visor_pos(pos_cm: Vec3, datum_offset_cm: Vec3 = (0.0, 0.0, 0.0)) -> np.ndarray:
    """Exact inverse of :func:`visor_pos_to_ue_cm`."""
    q = np.asarray(pos_cm, dtype=np.float64) - np.asarray(datum_offset_cm, dtype=np.float64)
    return np.array([q[0] / CM, -q[1] / CM, q[2] / CM])


def visor_vec_to_ue_cm(vec_m: Vec3) -> np.ndarray:
    """Free vector (velocity m/s -> cm/s): same axis map as positions, no datum offset."""
    v = np.asarray(vec_m, dtype=np.float64)
    return np.array([v[0] * CM, -v[1] * CM, v[2] * CM])


def ue_cm_to_visor_vec(vec_cm: Vec3) -> np.ndarray:
    """Exact inverse of :func:`visor_vec_to_ue_cm`."""
    v = np.asarray(vec_cm, dtype=np.float64)
    return np.array([v[0] / CM, -v[1] / CM, v[2] / CM])


def visor_quat_wxyz_to_ue_xyzw(q_wxyz: Vec3) -> np.ndarray:
    """MuJoCo ``(w, x, y, z)`` in RH ENU -> Unreal ``(x, y, z, w)`` in LH: ``[-qx, qy, -qz, qw]``."""
    w, x, y, z = (float(v) for v in q_wxyz)
    return np.array([-x, y, -z, w])


def ue_xyzw_to_visor_quat_wxyz(q_xyzw: Vec3) -> np.ndarray:
    """Exact inverse of :func:`visor_quat_wxyz_to_ue_xyzw`."""
    x, y, z, w = (float(v) for v in q_xyzw)
    return np.array([w, -x, y, -z])


def quat_wxyz_from_yaw(yaw: float) -> np.ndarray:
    """Rotation of ``yaw`` rad CCW about +Z as a ``wxyz`` quaternion."""
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])


# ---- legacy tuple helpers (original stub API, unchanged) --------------------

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


# ---------------------------------------------------------------------------
# Shared DEM + scene manifest
# ---------------------------------------------------------------------------

def sha256_file(path: Union[str, Path], chunk: int = 1 << 20) -> str:
    """Hex SHA-256 of a file's bytes (the ``dem.sha256`` of a manifest hashes the ``.npy`` file)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def verify_dem_sha256(npy_path: Union[str, Path], expected_sha256: str) -> bool:
    """True iff the ``.npy`` DEM file at ``npy_path`` hashes to ``expected_sha256``."""
    return sha256_file(npy_path) == str(expected_sha256).strip().lower()


@dataclass
class DemMetadata:
    """
    Heightfield shared by MuJoCo and STP.

    ``<file>`` is a 2-D ``float32`` ``.npy`` of terrain height in **meters** above the
    scene's z = 0 plane. ``dem[i, j]`` sits at ``x = ox + (j/(cols-1) - 0.5) * size_x`` and
    ``y = oy + (i/(rows-1) - 0.5) * size_y`` in VISOR ENU, so row 0 is the min-y (south) edge
    and col 0 the min-x (west) edge. STP's +Y is ENU -Y: flip rows (``np.flipud``) before a
    Landscape import (TODO(Phase 2A): verify this row-order assumption against Space Teams PRO's
    terrain importer in January). ``origin_xyz_m`` is the world position of the DEM center / height datum;
    ``datum_alt_m`` is the altitude of z = 0 above the lunar reference datum (informational for
    STP; MuJoCo ignores it).
    """

    file: str = ""
    dtype: str = "float32"
    rows: int = 0
    cols: int = 0
    size_xy_m: List[float] = field(default_factory=lambda: [0.0, 0.0])
    origin_xyz_m: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    datum_alt_m: float = 0.0
    sha256: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file": self.file, "dtype": self.dtype, "rows": int(self.rows), "cols": int(self.cols),
            "size_xy_m": [float(v) for v in self.size_xy_m],
            "origin_xyz_m": [float(v) for v in self.origin_xyz_m],
            "datum_alt_m": float(self.datum_alt_m), "sha256": self.sha256,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DemMetadata":
        missing = [k for k in ("file", "dtype", "rows", "cols", "size_xy_m", "origin_xyz_m", "datum_alt_m", "sha256")
                   if k not in d]
        if missing:
            raise ValueError(f"DEM metadata missing keys: {missing}")
        return cls(
            file=str(d["file"]), dtype=str(d["dtype"]), rows=int(d["rows"]), cols=int(d["cols"]),
            size_xy_m=[float(v) for v in d["size_xy_m"]], origin_xyz_m=[float(v) for v in d["origin_xyz_m"]],
            datum_alt_m=float(d["datum_alt_m"]), sha256=str(d["sha256"]),
        )


@dataclass
class SceneManifest:
    """
    Scene description written once per scenario by ``--export-stp-manifest``.

    ``static_colliders``: dicts ``{id, shape, pos_m, quat_wxyz, collidable, <shape dims>}`` in
    ``VISOR_RH_ENU_M`` (shapes: box / sphere / capsule / cylinder / ellipsoid / berm_segment).
    ``kinematic_entities``: ``{entity_id: {stp_actor, mujoco_body, sim_physics_in_ue}}`` - the ids
    that appear under ``entities`` in every :class:`STPFramePacket`.
    """

    schema_version: str = STP_SCHEMA_VERSION
    frame: str = VISOR_FRAME
    scenario: str = ""
    gravity_mps2: List[float] = field(default_factory=lambda: [0.0, 0.0, -1.62])
    dem: DemMetadata = field(default_factory=DemMetadata)
    static_colliders: List[Dict[str, Any]] = field(default_factory=list)
    kinematic_entities: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "frame": self.frame,
            "scenario": self.scenario,
            "gravity_mps2": [float(v) for v in self.gravity_mps2],
            "dem": self.dem.to_dict(),
            "static_colliders": [dict(c) for c in self.static_colliders],
            "kinematic_entities": {k: dict(v) for k, v in self.kinematic_entities.items()},
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SceneManifest":
        missing = [k for k in ("schema_version", "scenario", "gravity_mps2", "dem",
                               "static_colliders", "kinematic_entities") if k not in d]
        if missing:
            raise ValueError(f"scene manifest missing keys: {missing}")
        if str(d["schema_version"]).split(".")[0] != STP_SCHEMA_VERSION.split(".")[0]:
            raise ValueError(f"unsupported scene manifest schema_version {d['schema_version']!r}")
        return cls(
            schema_version=str(d["schema_version"]),
            frame=str(d.get("frame", VISOR_FRAME)),
            scenario=str(d["scenario"]),
            gravity_mps2=[float(v) for v in d["gravity_mps2"]],
            dem=DemMetadata.from_dict(d["dem"]),
            static_colliders=[dict(c) for c in d["static_colliders"]],
            kinematic_entities={k: dict(v) for k, v in d["kinematic_entities"].items()},
        )

    def to_json_file(self, path: Union[str, Path]) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return path

    @classmethod
    def from_json_file(cls, path: Union[str, Path]) -> "SceneManifest":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def load_dem(self, base_dir: Union[str, Path, None] = None, verify: bool = True) -> np.ndarray:
        """Load ``dem.file`` (relative to ``base_dir``), checking SHA-256, dtype and shape."""
        npy = Path(base_dir or ".") / self.dem.file
        if verify and not verify_dem_sha256(npy, self.dem.sha256):
            raise ValueError(f"DEM {npy} fails SHA-256 check (manifest {self.dem.sha256[:12]}...)")
        arr = np.load(npy, allow_pickle=False)
        if arr.dtype != np.dtype(self.dem.dtype):
            raise ValueError(f"DEM dtype {arr.dtype} != manifest {self.dem.dtype}")
        if arr.shape != (self.dem.rows, self.dem.cols):
            raise ValueError(f"DEM shape {arr.shape} != manifest ({self.dem.rows}, {self.dem.cols})")
        return arr


# ---------------------------------------------------------------------------
# Frame packet (MuJoCo -> STP)
# ---------------------------------------------------------------------------

def _round_list(v: Vec3, nd: int) -> List[float]:
    return [round(float(x), nd) + 0.0 for x in v]   # + 0.0 folds -0.0 into 0.0


def make_entity(pos_m: Vec3, quat_wxyz: Vec3, vel_mps: Optional[Vec3] = None,
                datum_offset_cm: Vec3 = (0.0, 0.0, 0.0)) -> Dict[str, List[float]]:
    """One ``entities[<id>]`` record from a VISOR-frame pose (+ optional world velocity)."""
    vel = visor_vec_to_ue_cm(vel_mps if vel_mps is not None else (0.0, 0.0, 0.0))
    return {
        "pos_cm": _round_list(visor_pos_to_ue_cm(pos_m, datum_offset_cm), 2),
        "quat_xyzw": _round_list(visor_quat_wxyz_to_ue_xyzw(quat_wxyz), 6),
        "vel_cm_s": _round_list(vel, 2),
    }


def make_ghost(pos_m: Vec3, quat_wxyz: Vec3, datum_offset_cm: Vec3 = (0.0, 0.0, 0.0)) -> Dict[str, List[float]]:
    """One ``overlays.ghosts[<id>]`` record: forecast pose at ``t + latency``."""
    return {
        "pos_cm": _round_list(visor_pos_to_ue_cm(pos_m, datum_offset_cm), 2),
        "quat_xyzw": _round_list(visor_quat_wxyz_to_ue_xyzw(quat_wxyz), 6),
    }


def status_name(code: float) -> str:
    """Planner status code (0 / 1 / 2) -> ``GREEN`` / ``AMBER`` / ``RED``."""
    return STP_STATUS_NAMES[min(max(int(code), 0), 2)]


def trailer_articulation(hitch_yaw_rad: float, hitch_pitch_rad: float) -> Dict[str, float]:
    """Hitch joint angles -> UE-sign degrees (yaw CW+, pitch nose-up+) relative to the tractor."""
    return {
        "hitch_yaw_deg": round(-math.degrees(hitch_yaw_rad), 3),
        "hitch_pitch_deg": round(-math.degrees(hitch_pitch_rad), 3),
    }


def crane_articulation(boom_yaw_rad: float, boom_pitch_rad: float, cable_length_m: float, hook_latched: bool,
                       hoist_tension_n: float, boom_tip_m: Vec3, hook_eye_m: Vec3,
                       datum_offset_cm: Vec3 = (0.0, 0.0, 0.0)) -> Dict[str, Any]:
    """Crane joint state in UE-sign degrees + the two rope end points (boom tip, hook eye) in UE cm."""
    return {
        "boom_yaw_deg": round(-math.degrees(boom_yaw_rad), 3),
        "boom_pitch_deg": round(math.degrees(boom_pitch_rad), 3),   # joint axis -Y: raising = +pitch
        "cable_length_m": round(float(cable_length_m), 4),
        "hook_latched": bool(hook_latched),
        "hoist_tension_n": round(float(hoist_tension_n), 2),
        "cable_endpoints_cm": [_round_list(visor_pos_to_ue_cm(boom_tip_m, datum_offset_cm), 2),
                               _round_list(visor_pos_to_ue_cm(hook_eye_m, datum_offset_cm), 2)],
    }


def colony_articulation(arm_q_rad: Sequence[float], cable_length_m: float, habitat_online: bool,
                        cable_head_m: Vec3, cable_plug_m: Vec3,
                        datum_offset_cm: Vec3 = (0.0, 0.0, 0.0)) -> Dict[str, Any]:
    """Scenario C svc_1 arm joints + HV cable endpoints / Habitat B power status."""
    names = ("arm_yaw_deg", "arm_shoulder_deg", "arm_elbow_deg", "arm_wrist_deg")
    out: Dict[str, Any] = {n: round(math.degrees(float(q)), 3) for n, q in zip(names, arm_q_rad)}
    out.update(
        cable_length_m=round(float(cable_length_m), 4),
        habitat_b_online=bool(habitat_online),
        cable_endpoints_cm=[_round_list(visor_pos_to_ue_cm(cable_head_m, datum_offset_cm), 2),
                            _round_list(visor_pos_to_ue_cm(cable_plug_m, datum_offset_cm), 2)],
    )
    return out


@dataclass
class STPFramePacket:
    """
    One MuJoCo -> STP datagram (``type: "frame"``), all spatial values in ``UE_LH_CM_ZUP``.

    ``entities``      id -> {pos_cm, quat_xyzw, vel_cm_s}  (ids = scene manifest ``kinematic_entities``)
    ``articulations`` ``trailer`` / ``crane`` / ``colony`` joint digests (see articulation helpers)
    ``overlays``      VISOR affordance digest: ``uncertainty_m``, ``ghosts`` (id -> {pos_cm, quat_xyzw}),
                      plus per-scenario ``dock_gate``, ``sway_cone``/``drop_reticle``, or colony ``mission``.
    """

    seq: int = 0
    sim_time_s: float = 0.0
    scenario: str = "wander"
    mode: str = "VISOR"
    latency_s: float = 0.0
    frame: str = STP_FRAME
    entities: Dict[str, Dict[str, List[float]]] = field(default_factory=dict)
    articulations: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    overlays: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "type": "frame",
            "schema_version": STP_SCHEMA_VERSION,
            "seq": int(self.seq),
            "sim_time_s": round(float(self.sim_time_s), 4),
            "scenario": self.scenario,
            "mode": self.mode,
            "latency_s": round(float(self.latency_s), 3),
            "frame": self.frame,
            "entities": self.entities,
            "articulations": self.articulations,
            "overlays": self.overlays,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "STPFramePacket":
        missing = [k for k in ("seq", "sim_time_s", "scenario", "mode", "latency_s", "frame",
                               "entities", "articulations", "overlays") if k not in d]
        if missing:
            raise ValueError(f"frame packet missing keys: {missing}")
        return cls(
            seq=int(d["seq"]), sim_time_s=float(d["sim_time_s"]), scenario=str(d["scenario"]),
            mode=str(d["mode"]), latency_s=float(d["latency_s"]), frame=str(d["frame"]),
            entities=d["entities"], articulations=d["articulations"], overlays=d["overlays"],
        )

    @classmethod
    def from_json(cls, text: Union[str, bytes]) -> "STPFramePacket":
        return cls.from_dict(json.loads(text))


# ---------------------------------------------------------------------------
# Reverse command packet (STP -> MuJoCo)
# ---------------------------------------------------------------------------

def _finite(x: Any, lim: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if not math.isfinite(v) else max(-lim, min(lim, v))


def parse_command_packet(msg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    STP command datagram -> (internal ``SimBridge`` command dicts, handshake flags).

    Every key is optional:
      ``cmd_vel``   {v m/s, w rad/s}
      ``crane_cmd`` {slew rad/s, luff rad/s, hoist m/s (+ = pay out), latch bool|null}
      ``mode``      "VISOR" | "BASELINE"
      ``latency_s`` emulated Earth-Moon RTT, seconds
      ``terrain_ready`` true once STP has loaded the DEM / manifest (consumed by the bridge)
    Rates are clamped to :data:`CMD_LIMITS`; non-finite values become 0.
    """
    cmds: List[Dict[str, Any]] = []
    flags: Dict[str, Any] = {}
    cv = msg.get("cmd_vel")
    if isinstance(cv, dict):
        cmds.append({"type": "cmd_vel", "v": _finite(cv.get("v", 0.0), CMD_LIMITS["v"]),
                     "w": _finite(cv.get("w", 0.0), CMD_LIMITS["w"])})
    cc = msg.get("crane_cmd")
    if isinstance(cc, dict):
        c: Dict[str, Any] = {"type": "crane_cmd",
                             "slew": _finite(cc.get("slew", 0.0), CMD_LIMITS["slew"]),
                             "luff": _finite(cc.get("luff", 0.0), CMD_LIMITS["luff"]),
                             "hoist": _finite(cc.get("hoist", 0.0), CMD_LIMITS["hoist"])}
        if cc.get("latch") is not None:
            c["latch"] = bool(cc["latch"])
        cmds.append(c)
    mode = str(msg.get("mode", "")).upper()
    if mode in ("VISOR", "BASELINE"):
        cmds.append({"type": "mode", "mode": mode})
    if "latency_s" in msg:
        cmds.append({"type": "set_latency", "latency_s": _finite(msg["latency_s"], 8.0)})
    if "terrain_ready" in msg:
        flags["terrain_ready"] = bool(msg["terrain_ready"])
    return cmds, flags


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------

def _is_loopback(host: str) -> bool:
    return host in ("localhost", "::1") or host.startswith("127.")


class StpBridge(SimBridge):
    """
    JSON/UDP adapter towards a Space Teams PRO session.

    * **dry-run** (no ``endpoint`` / ``host`` / ``port``): no sockets. Every outgoing message is
      still serialized (so non-finite values are caught) and kept in ``sent_log``; tests feed the
      reverse channel with :meth:`inject_command`. Default ``--bridge stp``.
    * **live**: non-blocking UDP send to ``host:port`` (default 127.0.0.1:15000) and, when
      ``cmd_port`` is set, a non-blocking receive socket bound on ``cmd_port`` (loopback unless the
      STP host is remote) that only accepts datagrams from the STP host address.

    Frame packets bypass the emulated Earth-Moon channels (the MuJoCo -> STP link is a local
    physics-to-render sync, not the operator link); reverse commands go through ``uplink``.
    """

    name = "stp"

    def __init__(self, endpoint: Optional[str] = None,
                 uplink: Optional[LatencyCommChannel] = None,
                 downlink: Optional[LatencyCommChannel] = None,
                 listen_port: Optional[int] = None,
                 *, host: Optional[str] = None, port: Optional[int] = None,
                 cmd_port: Optional[int] = None,
                 datum_offset_cm: Vec3 = (0.0, 0.0, 0.0)):
        super().__init__(uplink, downlink)
        self.endpoint: Optional[Tuple[str, int]] = None
        self.sock: Optional[socket.socket] = None
        self.cmd_sock: Optional[socket.socket] = None
        self.cmd_port: Optional[int] = None
        self.cmd_error: Optional[str] = None
        self.datum_offset_cm = tuple(float(v) for v in datum_offset_cm)
        self.sent_log: Deque[Dict[str, Any]] = deque(maxlen=200)
        self.frames_sent = 0
        self.send_errors = 0
        self.commands_received = 0
        self.rejected_datagrams = 0
        self.terrain_ready = False
        self._allowed_src: Optional[set] = None
        self._rx: Optional[socket.socket] = None

        if endpoint:
            h, _, p = endpoint.rpartition(":")
            host = host or h or None
            port = port if port is not None else int(p)
        if host is not None or port is not None:
            host = host or STP_DEFAULT_HOST
            port = int(port if port is not None else STP_DEFAULT_PORT)
            self.endpoint = (host, port)
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.sock.setblocking(False)
            if listen_port:  # legacy: receive on the send socket
                self.sock.bind(("0.0.0.0", int(listen_port)))
                self._rx = self.sock
            if cmd_port is not None:
                self._open_cmd_socket(host, int(cmd_port))
            try:
                ips = {socket.gethostbyname(host)}
            except OSError:
                ips = set()
            if _is_loopback(host):
                ips.add("127.0.0.1")
            self._allowed_src = ips or None

    # -- sockets ------------------------------------------------------------

    def _open_cmd_socket(self, host: str, cmd_port: int) -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.bind(("127.0.0.1" if _is_loopback(host) else "0.0.0.0", cmd_port))
        except OSError as exc:
            s.close()
            self.cmd_error = str(exc)
            print(f"[VISOR] STP command port {cmd_port} unavailable ({exc}); reverse channel disabled")
            return
        s.setblocking(False)
        self.cmd_sock = self._rx = s
        self.cmd_port = s.getsockname()[1]

    @property
    def dry_run(self) -> bool:
        return self.sock is None

    @property
    def live(self) -> bool:
        return self.sock is not None

    # -- send ---------------------------------------------------------------

    def _send(self, msg: Dict[str, Any]) -> bool:
        try:
            data = json.dumps(msg, separators=(",", ":"), allow_nan=False).encode("utf-8")
        except (TypeError, ValueError):
            self.send_errors += 1
            return False
        self.sent_log.append(msg)
        if self.sock is not None and self.endpoint is not None:
            try:
                self.sock.sendto(data, self.endpoint)
            except OSError:
                self.send_errors += 1
                return False
        return True

    def _emit(self, kind: str, payload: Dict[str, Any], t: float) -> None:
        self._send({"type": kind, "t": round(t, 4), "data": payload})

    def publish_frame(self, packet: Union[STPFramePacket, Dict[str, Any]]) -> bool:
        """Send one frame packet (non-blocking; a full socket buffer drops the frame)."""
        msg = packet.to_dict() if isinstance(packet, STPFramePacket) else dict(packet)
        ok = self._send(msg)
        if ok:
            self.frames_sent += 1
        return ok

    def send_hello(self, info: Dict[str, Any]) -> bool:
        """Announce the running scenario / manifest so STP can load its terrain."""
        return self._send({"type": "hello", "schema_version": STP_SCHEMA_VERSION, "frame": STP_FRAME, **info})

    def publish_telemetry(self, row, t=0.0):
        self.downlink.send(t, ("telemetry", telemetry_to_ue(row)))
        for kind, payload in self.downlink.receive(t):
            self._emit(kind, payload, t)

    def publish_overlay_summary(self, overlay, t=0.0):
        self.downlink.send(t, ("overlays", dict(overlay)))

    # -- receive ------------------------------------------------------------

    def inject_command(self, msg: Dict[str, Any], t: float = 0.0) -> None:
        """Feed a reverse-channel message without a socket (tests / in-memory loopback)."""
        self._ingest(msg, t)

    def _ingest(self, msg: Any, t: float) -> None:
        if not isinstance(msg, dict):
            return
        kind = msg.get("type", "command")
        if kind != "command":  # legacy per-command message (original stub contract)
            cmd = msg
            if cmd.get("type") == "cmd_vel" and cmd.get("_frame") == "UE_LH_cm_deg":
                # UE forward cm/s, yaw-rate deg/s clockwise -> ENU m/s, rad/s CCW
                cmd = {"type": "cmd_vel", "v": cmd.get("v", 0.0) / CM, "w": -math.radians(cmd.get("w", 0.0))}
            self.commands_received += 1
            self.uplink.send(t, cmd)
            return
        cmds, flags = parse_command_packet(msg)
        if "terrain_ready" in flags:
            self.terrain_ready = flags["terrain_ready"]
        self.commands_received += 1
        for c in cmds:
            self.uplink.send(t, c)

    def _drain(self, t: float) -> None:
        if self._rx is None:
            return
        while True:
            try:
                data, addr = self._rx.recvfrom(65535)
            except (BlockingIOError, OSError):
                break
            if self._allowed_src is not None and addr[0] not in self._allowed_src:
                self.rejected_datagrams += 1
                continue
            try:
                msg = json.loads(data.decode("utf-8"))
            except ValueError:
                continue
            self._ingest(msg, t)

    def poll_commands(self, t=0.0) -> List[Dict[str, Any]]:
        self._drain(t)
        return list(self.uplink.receive(t))

    # -- start-up handshake -------------------------------------------------

    def wait_for_terrain_ready(self, timeout_s: float = 60.0, hello: Optional[Dict[str, Any]] = None,
                               resend_s: float = 0.5, poll_s: float = 0.02) -> bool:
        """
        Block until STP reports ``terrain_ready`` (re-sending ``hello`` every ``resend_s``).
        Returns False on timeout, or immediately in dry-run / without a reverse channel. Other
        commands that arrive meanwhile stay queued for the next ``poll_commands``.
        """
        if self.terrain_ready:
            return True
        if self.dry_run or self._rx is None:
            return False
        t_end = time.monotonic() + timeout_s
        next_hello = 0.0
        while time.monotonic() < t_end:
            now = time.monotonic()
            if hello is not None and now >= next_hello:
                self.send_hello(hello)
                next_hello = now + resend_s
            self._drain(0.0)
            if self.terrain_ready:
                return True
            time.sleep(poll_s)
        return False

    def close(self):
        for s in (self.sock, self.cmd_sock):
            if s is not None:
                s.close()
        self.sock = self.cmd_sock = self._rx = None


STPBridge = StpBridge  # preferred spelling in docs / new code
