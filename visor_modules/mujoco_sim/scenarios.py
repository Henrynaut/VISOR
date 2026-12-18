"""
Scenario MJCF builders: Wander arena, Scenario A habitat docking bay,
Scenario B lander crane + carrier. Matte boulders and south-pole lighting.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np


from visor_modules.config import (
    AUTO_CRUISE, AUTO_WHEEL_ACCEL, BERM_KEEPOUT, BOOM_LEN, BOOM_PITCH0,
    BOOM_PITCH_RANGE, BOOM_TIP_DROP, BOOM_YAW0, BOOM_YAW_CARRIER, BOOM_YAW_RANGE,
    CABLE_RANGE, CARRIER_BED, CARRIER_BED_Z, CHOCK_SAFE, CORE_COLUMNS,
    CRANE_BOOM_Z, CRANE_COLUMNS, CRANE_TURRET_Z, DATA_DIR, DOCK_GAP_TOL,
    DOCK_LAT_TOL, DOCK_YAW_TOL_DEG, FRAME_DT, FRAMES_PER_SAMPLE, G_LUNAR,
    HALF_TRACK, HAZARD_SLOW, HAZARD_STOP, HFIELD_NCOL, HFIELD_NROW, HFIELD_PEAK,
    HITCH_AMBER_DEG, HITCH_GAUGE_AMBER, HITCH_GAUGE_RED, HITCH_LIMIT,
    HITCH_PITCH_LIMIT, HITCH_RED_DEG, HITCH_X, HITCH_Z, HOIST_ACCEL, HOIST_DRUM_R,
    HOIST_KP, HOIST_KV, HOIST_RATE, HOIST_TENSION_LIMIT, HOOK_ABOVE_COM, HOOK_MASS,
    IDLE_SPEED, KEY_ESCAPE, KEY_F1, KEY_F2, KEY_F3, KEY_LBRACKET, KEY_LSHIFT,
    KEY_RBRACKET, KEY_RSHIFT, KEY_SPACE, KEY_TAB, LANDER_XY, LATENCY_DEFAULT,
    LATENCY_MAX, LATENCY_MIN, LATENCY_STEP, LUFF_RATE, LUNAR_GRAVITY, MAN_V, MAN_W,
    MOD_SHIFT, MOONBOT_DIR, N_ROVERS_DEFAULT, OVERLAY_INSET, OVERLAY_LINE_EXTRA,
    PAD_CENTER, PAD_HALF, PAYLOAD_HH, PAYLOAD_MASS, PAYLOAD_R, PAYLOAD_TOP,
    PHYS_DT, RAY_COUNT, RAY_FAN_DEG, RAY_MAX_DIST, RAY_SEGMENTS, RAY_WARN_DIST,
    REGOLITH_TEX_RES, ROCK_KEEPOUT_MARGIN, ROLLOUT_COLUMNS, ROLLOUT_DIR, ROOT,
    SCENARIO_BUTTONS, SCENARIO_TITLES, SCENARIOS, SCHEMA_PATH, SETTLE_S, SKID_KV,
    SKID_KW, SLEW_RATE, STAGE_H, STAGE_HALF, SUBSTEPS, SUN_ELEV_DEG,
    SUN_TRAVEL_AZ_DEG, SWAY_AMBER_DEG, SWAY_RED_DEG, TA_BASE, TA_BAY_C, TA_BAY_HALF,
    TA_DOCK_FACE_X, TA_DOCK_TRAILER_X, TA_DOCK_Y, TA_DOCK_Z, TA_HUB_C, TA_HUB_R,
    TA_PAD_C, TA_PAD_HALF, TA_SPAWN, TB_BASE, TERRAIN_HALF_X, TERRAIN_HALF_Y,
    TRAILER_BED, TRAILER_COLUMNS, TRAILER_DEMO_PERIOD, TRAILER_HALF_W,
    TRAILER_HATCH_OFF, TRAILER_L, TRAILER_MODULE_HL, TRAILER_MODULE_R, TRAJ_DT,
    TRAJ_HORIZON_S, TRIAL_COLUMNS, TRIALS_CSV, TURN_RATE, WAYPOINT_REACH,
    WANDER_TURN_GAIN, WHEEL_CMD_MAX, WHEEL_R, WHEEL_SPEED, WHEEL_Z, WINDOW_H,
    WINDOW_STEPS, WINDOW_W, K, _lerp_rgba, euler_zyx, frame_from_z,
    hitch_risk_level, risk_rgba, rot_z, vw_to_wheels, wheels_to_vw, wrap_pi,
    yaw_from_mat,
)

from visor_modules.bridges.stp_bridge import STP_SCHEMA_VERSION, SceneManifest, VISOR_FRAME
from visor_modules.state import CameraState, ScenarioWorld
from visor_modules.mujoco_sim.terrain import (
    TerrainMap, export_dem_npy, generate_colony_heightfield, generate_heightfield,
    generate_worksite_heightfield,
)

ROVER_COLORS = [(0.20, 0.55, 0.85), (0.85, 0.35, 0.25), (0.30, 0.75, 0.45)]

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



def _scene_header(model_name: str, extra_assets: str = "") -> str:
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
    <material name="pad_mat" rgba="0.46 0.45 0.42 1" reflectance="0.0" specular="0.02"/>{extra_assets}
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
# Space Teams PRO hybrid backend: kinematic entity map + scene manifest export
# ---------------------------------------------------------------------------

# entity id -> (MuJoCo body, default STP actor). Ids key ``entities`` in every STPFramePacket
# and ``kinematic_entities`` in the scene manifest; STP actors are moved kinematically only.
STP_ENTITY_MAP: Dict[str, Dict[str, Tuple[str, str]]] = {
    "wander": {
        "rover_0": ("r0_chassis", "LTV_Rover_1"),
        "rover_1": ("r1_chassis", "LTV_Rover_2"),
        "rover_2": ("r2_chassis", "LTV_Rover_3"),
    },
    "trailer": {
        "rover_0": ("r0_chassis", "LTV_Tractor_1"),
        "trailer_0": ("trailer", "Hab_Trailer_1"),
    },
    "crane": {
        "carrier_0": ("r0_chassis", "LTV_Carrier_1"),
        "crane_0": ("lander", "LSMS_Crane_1"),
        "payload_0": ("payload", "Hab_Module_1"),
        "hook_0": ("hook", "Crane_Hook_1"),
    },
    "colony": {
        "scout_1": ("r0_chassis", "Colony_Scout_1"),
        "push_1": ("r1_chassis", "Colony_Push_1"),
        "push_2": ("r2_chassis", "Colony_Push_2"),
        "push_3": ("r3_chassis", "Colony_Push_3"),
        "push_4": ("r4_chassis", "Colony_Push_4"),
        "tug_1": ("r5_chassis", "Colony_Tug_1"),
        "svc_1": ("r6_chassis", "Colony_Svc_1"),
        "boulder_0": ("boulder", "Colony_Monolith_1"),
        "truss_0": ("truss", "Colony_Truss_1"),
        "cable_head": ("cable_head", "Colony_Cable_Head"),
        "cable_plug": ("cable_plug", "Colony_Cable_Plug"),
    },
}

# Rover index -> entity id (affordance ghosts are keyed by rover index)
STP_ROVER_ENTITY: Dict[str, Dict[int, str]] = {
    "wander": {0: "rover_0", 1: "rover_1", 2: "rover_2"},
    "trailer": {0: "rover_0"},
    "crane": {0: "carrier_0"},
    "colony": {0: "scout_1", 1: "push_1", 2: "push_2", 3: "push_3", 4: "push_4", 5: "tug_1", 6: "svc_1"},
}

_BERM_HEIGHT_M = 0.50   # generate_worksite_heightfield defaults (berms are baked into the DEM)
_BERM_SIGMA_M = 0.80


def _static_colliders(sim: Any) -> List[Dict[str, Any]]:
    """Welded-to-world geoms (boulders, habitat, lander / crane pedestal, stage) + berm segments."""
    import mujoco  # lazy: only the exporter needs it

    m, d = sim.model, sim.data
    dims = {
        int(mujoco.mjtGeom.mjGEOM_BOX): ("box", lambda s: {"half_extents_m": [s[0], s[1], s[2]]}),
        int(mujoco.mjtGeom.mjGEOM_SPHERE): ("sphere", lambda s: {"radius_m": s[0]}),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE): ("capsule", lambda s: {"radius_m": s[0], "half_length_m": s[1]}),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER): ("cylinder", lambda s: {"radius_m": s[0], "half_height_m": s[1]}),
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): ("ellipsoid", lambda s: {"half_extents_m": [s[0], s[1], s[2]]}),
    }
    out: List[Dict[str, Any]] = []
    quat = np.zeros(4)
    for g in range(m.ngeom):
        body = int(m.geom_bodyid[g])
        if int(m.body_weldid[body]) != 0:
            continue                                   # moves relative to the world
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        collidable = bool(int(m.geom_contype[g]) | int(m.geom_conaffinity[g]))
        if int(m.geom_type[g]) not in dims or not (collidable or name == "landing_pad"):
            continue
        shape, size_fn = dims[int(m.geom_type[g])]
        mujoco.mju_mat2Quat(quat, d.geom_xmat[g])
        owner = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, body) or "static") if body else "static"
        entry: Dict[str, Any] = {
            "id": name or f"{owner}_geom_{g:03d}",
            "shape": shape,
            "pos_m": [round(float(v), 4) for v in d.geom_xpos[g]],
            "quat_wxyz": [round(float(v), 6) for v in quat],
            "collidable": collidable,
        }
        entry.update({k: ([round(float(x), 4) for x in v] if isinstance(v, list) else round(float(v), 4))
                      for k, v in size_fn([float(x) for x in m.geom_size[g]]).items()})
        out.append(entry)
    for k, (x0, y0, x1, y1) in enumerate(sim.world.berms):   # trailer-scenario regolith berms
        yaw = math.atan2(y1 - y0, x1 - x0)
        out.append({
            "id": f"berm_{k}", "shape": "berm_segment",
            "pos_m": [round(0.5 * (x0 + x1), 4), round(0.5 * (y0 + y1), 4), 0.0],
            "quat_wxyz": [round(math.cos(0.5 * yaw), 6), 0.0, 0.0, round(math.sin(0.5 * yaw), 6)],
            "collidable": True,
            "half_length_m": round(0.5 * math.hypot(x1 - x0, y1 - y0), 4),
            "height_m": _BERM_HEIGHT_M, "sigma_m": _BERM_SIGMA_M, "baked_in_dem": True,
        })
    return out


def build_scene_manifest(sim: Any, dem) -> SceneManifest:
    """``SceneManifest`` for a built ``VisorSim`` (``dem`` = :class:`DemMetadata` of the exported file)."""
    return SceneManifest(
        schema_version=STP_SCHEMA_VERSION,
        frame=VISOR_FRAME,
        scenario=sim.scenario,
        gravity_mps2=[float(v) for v in sim.model.opt.gravity],
        dem=dem,
        static_colliders=_static_colliders(sim),
        kinematic_entities={
            eid: {"stp_actor": actor, "mujoco_body": body, "sim_physics_in_ue": False}
            for eid, (body, actor) in STP_ENTITY_MAP[sim.scenario].items()
        },
    )


def export_scene_manifest(sim: Any, out_dir: Union[str, Path]) -> Tuple[Path, Path]:
    """
    Write ``<scenario>_dem.npy`` + ``<scenario>_manifest.json`` for a built ``VisorSim`` into ``out_dir``.
    Returns ``(dem_path, manifest_path)``.
    """
    out_dir = Path(out_dir)
    dem = export_dem_npy(sim.world.elevation, out_dir, sim.scenario)
    manifest = build_scene_manifest(sim, dem)
    path = manifest.to_json_file(out_dir / f"{sim.scenario}_manifest.json")
    return out_dir / dem.file, path
