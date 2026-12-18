"""
Scenario C MJCF builder - established south-pole colony + 7-robot construction swarm.

Static infrastructure (habitat cluster, Habitat B expansion site, landing pad + blast berm,
fission plant, VSATs, ISRU crater-rim plant, Charging & Comms Hub) is built from primitives and
grounded on the generated DEM (every footing reaches below the lowest local terrain sample).
Dynamic props: 1.2 t faceted monolith, 12 regolith berm chunks, a long solar-wing truss hung
from two rover cradles, plus kinematic (mocap) battery ORUs and power-cable beads.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from visor_modules.config import (
    HFIELD_NCOL, HFIELD_NROW, TC_BASE, TC_BAY_POSE, TC_BOULDER_HALF, TC_BOULDER_MU,
    TC_FISSION_C, TC_HAB_A_C, TC_HAB_B_C, TC_HAB_B_HL, TC_HAB_B_R, TC_HUB_TERMINAL,
    TC_LANDING_C, TC_LANES_DEG, TC_LAT_FMAX, TC_N_BEADS, TC_PAD_C, TC_PAD_R, TC_PEDESTAL,
    TC_PUSH_FMAX, TC_RACK_SLOTS, TC_RIDE_H, TC_ROCK_R0, TC_ROVER_HALF, TC_ROVER_ROLES,
    TC_SCOUT_CRATER, TC_SECTOR_C, TC_SECTOR_HALF, TC_SOCKET_DZ, TC_SPAWNS, TC_SPOIL_C,
    TC_SPOIL_HALF, TC_TRUSS_GOAL, TC_TRUSS_LEN, TC_TRUSS_LIFT, TC_TRUSS_PIN, TC_TRUSS_START,
    TC_WHEEL_R, TC_WHEEL_Z, TC_YAW_TMAX, TERRAIN_HALF_X, TERRAIN_HALF_Y,
)
from visor_modules.state import CameraState, ScenarioWorld
from visor_modules.mujoco_sim.terrain import TerrainMap, generate_colony_heightfield
from visor_modules.mujoco_sim.scenarios import (
    SUN_TRAVEL_AZ_DEG, _rock_body_xml, _rover_sensors_only, _scene_header, _sun_xml,
)

COLONY_COLORS = {
    "scout": (0.16, 0.60, 0.92),    # cyan / blue overwatch
    "pusher": (0.93, 0.64, 0.12),   # amber / gold dozer-graders
    "tug": (0.08, 0.64, 0.62),      # teal spooler / truss
    "svc": (0.10, 0.68, 0.34),      # emerald manipulator
}
COLONY_MASS = {"scout": 170.0, "pusher": 260.0, "tug": 240.0, "svc": 240.0}
COLONY_WHEEL_XS = (-0.40, 0.0, 0.40)
COLONY_HALF_TRACK = 0.27
# svc_1 4-DOF manipulator (chassis frame) - shared with the IK in colony.py
ARM_BASE_LOCAL = (0.20, 0.0, 0.115)
ARM_SH_Z = 0.09
ARM_L1, ARM_L2, ARM_L3 = 0.62, 0.56, 0.17
ARM_STOW = (0.0, 1.35, -2.55, -0.37)     # yaw, shoulder, elbow, wrist (rad)
ARM_REACH = ARM_L1 + ARM_L2 - 0.06
# Truss cradles (tug_1 front +x, svc_1 rear -x); pin height when the cradle slide is at 0
CRADLE_LOCAL_X = 0.40
CRADLE_Z = 0.12
CRADLE_PIN_DZ = 0.90
TRUSS_PIN_H = TC_RIDE_H + CRADLE_Z + CRADLE_PIN_DZ      # pin height above the regolith (1.33 m)
OUTLET_LOCAL = (-0.60, 0.0, -0.15)       # tug_1 rear cable outlet (chassis frame)
DRUM_LOCAL = (-0.33, 0.0, 0.30)
ORU_BAY_LOCAL = (-0.24, 0.0, 0.205)      # ORU centre in a pusher battery bay (chassis frame)
ORU_HALF = (0.13, 0.16, 0.085)
ORU_HANDLE_DZ = ORU_HALF[2] + 0.05
SCOUT_HEAD_LOCAL = (-0.20, 0.0, 1.33)
BERM_ROCK_HALF = (0.17, 0.15, 0.12)
BERM_ROCK_OFFS = ((0.0, -0.205), (0.0, 0.205), (0.42, 0.0))   # (radial, tangential) per lane
RACK_SHELF_DZ = 0.52
BLADE_FRONT_X = 0.67

_NC = dict(contype="0", conaffinity="0")


def colony_rock_layout() -> List[Tuple[float, float, float]]:
    """Staged regolith chunks: 3 per grader lane at TC_ROCK_R0 (x, y, yaw)."""
    hx, hy = TC_HAB_B_C
    out = []
    for k, a in enumerate(TC_LANES_DEG):
        th = math.radians(a)
        c = (hx + TC_ROCK_R0 * math.cos(th), hy + TC_ROCK_R0 * math.sin(th))
        t = (-math.sin(th), math.cos(th))
        for j, (dr, dt) in enumerate(BERM_ROCK_OFFS):
            out.append((c[0] + math.cos(th) * dr + t[0] * dt, c[1] + math.sin(th) * dr + t[1] * dt,
                        th + 0.12 * (j - 1) + 0.05 * k))
    return out


def _fmt(v) -> str:
    if isinstance(v, (tuple, list)):
        return " ".join(f"{float(x):.4f}" for x in v)
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def _cg(geom: str, **kw) -> str:
    """Tiny MJCF geom formatter (floats -> 4 decimals)."""
    return f'<geom type="{geom}" ' + " ".join(f'{k}="{_fmt(v)}"' for k, v in kw.items()) + "/>"


def _colony_wheels(p: str) -> str:
    out = []
    for y_off, side in ((COLONY_HALF_TRACK, "L"), (-COLONY_HALF_TRACK, "R")):
        for wi, wx in enumerate(COLONY_WHEEL_XS):
            n = f"{p}_w{side}{wi}"
            spokes = "".join(
                _cg("box", size=(0.012, 0.047, 0.03), pos=(0.12 * math.cos(a), 0, 0.12 * math.sin(a)),
                    euler=(0, -a, 0), rgba=(0.22, 0.22, 0.24, 1), mass=0.02, **_NC)
                for a in (0.0, 1.0472, 2.0944, 3.1416, 4.1888, 5.2360))
            out.append(
                f'<body name="{n}" pos="{wx:.3f} {y_off:.3f} {TC_WHEEL_Z:.3f}">'
                f'<joint name="{n}_j" type="hinge" axis="0 1 0" damping="0.05" armature="0.02"/>'
                f'<geom name="{n}_g" type="cylinder" size="{TC_WHEEL_R} 0.045" euler="1.5707963 0 0" '
                f'rgba="0.13 0.13 0.15 1" friction="0.05 0.002 0.0002" priority="2" condim="3" mass="4"/>'
                + _cg("cylinder", size=(0.075, 0.048), euler=(1.5707963, 0, 0), rgba=(0.55, 0.56, 0.58, 1),
                      material="metal", mass=0.1, **_NC)
                + spokes + "</body>"
            )
    return "".join(out)


def _cradle_xml(p: str, sx: float, rgb) -> str:
    r, g, b = rgb
    return (
        f'<body name="{p}_cradle" pos="{sx * CRADLE_LOCAL_X:.3f} 0 {CRADLE_Z:.3f}">'
        f'<joint name="{p}_lift" type="slide" axis="0 0 1" range="-0.03 {TC_TRUSS_LIFT + 0.08:.3f}" '
        f'damping="400" armature="2"/>'
        + _cg("box", size=(0.04, 0.05, 0.42), pos=(0, 0, 0.42), material="metal", rgba=(0.62, 0.63, 0.66, 1),
              mass=3.0, **_NC)
        + _cg("box", size=(0.05, 0.27, 0.025), pos=(0, 0, CRADLE_PIN_DZ + 0.03), rgba=(r, g, b, 1),
              material="rover_paint", mass=1.0, **_NC)
        + "".join(_cg("box", size=(0.03, 0.02, 0.17), pos=(0, sy * 0.25, CRADLE_PIN_DZ - 0.12),
                      rgba=(r * 0.8, g * 0.8, b * 0.8, 1), mass=0.5, **_NC) for sy in (1, -1))
        + _cg("cylinder", size=(0.025, 0.27), pos=(0, 0, CRADLE_PIN_DZ), euler=(1.5707963, 0, 0),
              material="metal", rgba=(0.30, 0.30, 0.33, 1), mass=0.3, **_NC)
        + f'<geom name="{p}_cradle_lamp" type="box" size="0.02 0.04 0.015" pos="0 0 {CRADLE_PIN_DZ + 0.07:.3f}" '
          f'material="lamp" rgba="0.30 0.22 0.05 1" contype="0" conaffinity="0" mass="0.02"/>'
        + f'<site name="{p}_pin" pos="0 0 {CRADLE_PIN_DZ:.3f}" size="0.03" rgba="1 1 1 0"/>'
        + "</body>"
    )


def _colony_arm_xml(p: str) -> str:
    bx, by, bz = ARM_BASE_LOCAL
    w = (0.92, 0.93, 0.94, 1)
    acc = (0.10, 0.68, 0.34, 1)
    y0, s0, e0, w0 = ARM_STOW
    return (
        f'<body name="{p}_arm_base" pos="{bx} {by} {bz}">'
        f'<joint name="{p}_arm_yaw" type="hinge" axis="0 0 1" range="-3.1 3.1" damping="6" armature="0.05" ref="0"/>'
        + _cg("cylinder", size=(0.075, 0.045), pos=(0, 0, 0.045), material="metal", rgba=(0.55, 0.56, 0.6, 1),
              mass=2.0, **_NC)
        + f'<body name="{p}_arm_l1" pos="0 0 {ARM_SH_Z}">'
        f'<joint name="{p}_arm_sh" type="hinge" axis="0 -1 0" range="-0.8 2.4" damping="8" armature="0.05"/>'
        + _cg("capsule", fromto=(0, 0, 0, ARM_L1, 0, 0), size=(0.042,), rgba=w, material="rover_paint", mass=2.0, **_NC)
        + _cg("cylinder", size=(0.055, 0.05), euler=(1.5707963, 0, 0), rgba=acc, material="rover_paint", mass=0.3,
              **_NC)
        + f'<body name="{p}_arm_l2" pos="{ARM_L1} 0 0">'
        f'<joint name="{p}_arm_el" type="hinge" axis="0 -1 0" range="-2.95 0.6" damping="5" armature="0.03"/>'
        + _cg("capsule", fromto=(0, 0, 0, ARM_L2, 0, 0), size=(0.034,), rgba=w, material="rover_paint", mass=1.3, **_NC)
        + _cg("cylinder", size=(0.046, 0.045), euler=(1.5707963, 0, 0), rgba=acc, material="rover_paint", mass=0.2,
              **_NC)
        + f'<body name="{p}_arm_wr" pos="{ARM_L2} 0 0">'
        f'<joint name="{p}_arm_wr" type="hinge" axis="0 -1 0" range="-3.0 3.0" damping="2" armature="0.02"/>'
        + _cg("box", size=(0.06, 0.045, 0.04), pos=(0.05, 0, 0), material="metal", rgba=(0.35, 0.36, 0.4, 1),
              mass=0.4, **_NC)
        + "".join(_cg("box", size=(0.035, 0.008, 0.03), pos=(ARM_L3 - 0.03, sy * 0.05, 0),
                      rgba=(0.18, 0.18, 0.2, 1), mass=0.05, **_NC) for sy in (1, -1))
        + f'<site name="{p}_grip" pos="{ARM_L3} 0 0" size="0.02" rgba="0.2 1 0.5 0"/>'
        + "</body></body></body></body>"
    )


def _colony_rover_xml(i: int, role: str, x: float, y: float, z: float, yaw: float) -> str:
    """Compact 1.1 m x 0.64 m six-wheel colony utility rover with a role-specific rig."""
    r, g, b = COLONY_COLORS[role]
    p = f"r{i}"
    rig: List[str] = []
    rig_mass = 0.0
    dark = (r * 0.55, g * 0.55, b * 0.55, 1)
    if role == "pusher":
        bl = ('contype="2" conaffinity="2" priority="3" friction="0.8 0.02 0.002" material="metal" '
              'rgba="0.32 0.32 0.35 1"')
        rig.append(f'<geom name="{p}_blade" type="box" size="0.03 0.19 0.24" pos="0.64 0 0" mass="10" {bl}/>')
        for sy in (1, -1):
            rig.append(f'<geom name="{p}_blade_{"L" if sy > 0 else "R"}" type="box" size="0.03 0.085 0.24" '
                       f'pos="0.6825 {sy * 0.2636:.4f} 0" euler="0 0 {-sy * 0.5236:.4f}" mass="3" {bl}/>')
            rig.append(_cg("capsule", fromto=(0.44, sy * 0.12, -0.03, 0.62, sy * 0.12, 0.0), size=(0.022,),
                           material="metal", rgba=(0.5, 0.5, 0.53, 1), mass=1.0, **_NC))
            rig.append(_cg("capsule", fromto=(0.30, sy * 0.15, 0.10, 0.61, sy * 0.15, 0.14), size=(0.018,),
                           rgba=(0.85, 0.85, 0.86, 1), mass=0.5, **_NC))
        rig.append(_cg("box", size=(0.005, 0.19, 0.03), pos=(0.672, 0, 0.21), rgba=(r, g, b, 1),
                       material="rover_paint", mass=0.05, **_NC))
        rig_mass += 18.0
        bxl, byl, bzl = ORU_BAY_LOCAL
        hx_, hy_, hz_ = ORU_HALF
        for (cx, cy, sx, sy) in ((bxl, byl + hy_ + 0.02, hx_ + 0.03, 0.012), (bxl, byl - hy_ - 0.02, hx_ + 0.03, 0.012),
                                 (bxl + hx_ + 0.02, byl, 0.012, hy_ + 0.03), (bxl - hx_ - 0.02, byl, 0.012, hy_ + 0.03)):
            rig.append(_cg("box", size=(sx, sy, 0.045), pos=(cx, cy, 0.155), material="metal",
                           rgba=(0.25, 0.26, 0.28, 1), mass=0.2, **_NC))
        if i != 1:   # push_1's ORU is the swappable mocap module (oru_a)
            rig.append(_cg("box", size=ORU_HALF, pos=ORU_BAY_LOCAL, rgba=(0.20, 0.21, 0.24, 1), material="metal",
                           mass=0.5, **_NC))
            rig.append(_cg("box", size=(0.10, 0.02, 0.012), pos=(bxl, byl, bzl + hz_ + 0.012),
                           rgba=(0.95, 0.80, 0.15, 1), mass=0.02, **_NC))
        rig.append(_cg("box", size=(0.09, 0.15, 0.05), pos=(0.22, 0, 0.165), rgba=dark, material="rover_paint",
                       mass=1.0, **_NC))
    elif role == "scout":
        hx_, _, hz_ = SCOUT_HEAD_LOCAL
        g3 = dict(group="3", **_NC)
        rig.append(_cg("cylinder", size=(0.035, 0.60), pos=(hx_, 0, 0.70), material="metal",
                       rgba=(0.80, 0.82, 0.85, 1), mass=2.0, **g3))
        rig.append(_cg("cylinder", size=(0.06, 0.03), pos=(hx_, 0, 0.13), rgba=(r, g, b, 1), material="rover_paint",
                       mass=0.5, **_NC))
        rig.append(_cg("capsule", fromto=(0.25, -0.18, 0.11, 0.25, -0.18, 0.75), size=(0.006,),
                       rgba=(0.85, 0.85, 0.85, 1), mass=0.05, **g3))
        rig.append(_cg("box", size=(0.22, 0.20, 0.008), pos=(0.12, 0, 0.122), euler=(0, -0.12, 0),
                       material="pv_deep", mass=0.5, **_NC))
        rig.append(
            f'<body name="{p}_head" pos="{hx_} 0 {hz_}">'
            f'<joint name="{p}_pan" type="hinge" axis="0 0 1" range="-3.1 3.1" damping="1.5" armature="0.02"/>'
            + _cg("cylinder", size=(0.05, 0.025), material="metal", rgba=(0.3, 0.3, 0.33, 1), mass=0.3, **g3)
            + f'<body name="{p}_tilt" pos="0 0 0.06">'
            f'<joint name="{p}_tilt" type="hinge" axis="0 -1 0" range="-1.25 0.7" damping="1.0" armature="0.02"/>'
            + _cg("box", size=(0.07, 0.11, 0.045), rgba=(r, g, b, 1), material="rover_paint", mass=0.4, **g3)
            + "".join(_cg("cylinder", size=(0.032, 0.02), pos=(0.08, sy * 0.05, 0), euler=(0, 1.5707963, 0),
                          rgba=(0.05, 0.05, 0.07, 1), mass=0.02, **g3) for sy in (1, -1))
            + _cg("cylinder", size=(0.045, 0.03), pos=(0, 0, 0.075), rgba=(0.15, 0.15, 0.17, 1), mass=0.1, **g3)
            + _cg("cylinder", size=(0.047, 0.006), pos=(0, 0, 0.075), material="lamp", rgba=(0.2, 0.9, 1.0, 1),
                  mass=0.01, **g3)
            + f'<site name="{p}_mast_cam" pos="0.10 0 0" size="0.02" rgba="1 1 1 0"/>'
            + f'<site name="{p}_mast_lidar" pos="0.02 0 0.08" size="0.02" rgba="1 1 1 0"/>'
            + f'<light name="{p}_spot" mode="fixed" pos="0.09 0 -0.03" dir="1 0 -0.12" diffuse="0.45 0.47 0.50" '
              f'specular="0.05 0.05 0.05" cutoff="34" exponent="10" castshadow="false"/>'
            + "</body></body>"
        )
        rig_mass += 3.5
    elif role == "tug":
        dx, _, dz = DRUM_LOCAL
        rig.append(_cg("cylinder", size=(0.165, 0.17), pos=(dx, 0, dz), euler=(1.5707963, 0, 0),
                       material="hv_cable", mass=6.0, **_NC))
        for sy in (1, -1):
            rig.append(_cg("cylinder", size=(0.215, 0.012), pos=(dx, sy * 0.185, dz), euler=(1.5707963, 0, 0),
                           rgba=(r, g, b, 1), material="rover_paint", mass=0.6, **_NC))
            rig.append(_cg("box", size=(0.03, 0.012, 0.10), pos=(dx, sy * 0.20, 0.17), material="metal",
                           rgba=(0.5, 0.5, 0.53, 1), mass=0.4, **_NC))
        rig.append(_cg("box", size=(0.05, 0.06, 0.10), pos=(-0.55, 0, 0.0), material="metal",
                       rgba=(0.32, 0.32, 0.35, 1), mass=0.6, **_NC))
        rig.append(_cg("capsule", fromto=(dx - 0.12, 0, dz - 0.12, -0.56, 0, -0.10), size=(0.016,),
                       material="hv_cable", mass=0.2, **_NC))
        rig.append(_cradle_xml(p, +1.0, (r, g, b)))
        rig.append(f'<site name="{p}_outlet" pos="{OUTLET_LOCAL[0]} {OUTLET_LOCAL[1]} {OUTLET_LOCAL[2]}" '
                   f'size="0.02" rgba="1 1 1 0"/>')
        rig.append(f'<site name="{p}_drum" pos="{dx} 0 {dz}" size="0.02" rgba="1 1 1 0"/>')
        rig_mass += 18.0
    elif role == "svc":
        rig.append(_cradle_xml(p, -1.0, (r, g, b)))
        rig.append(_colony_arm_xml(p))
        rig.append(_cg("box", size=(0.10, 0.14, 0.04), pos=(-0.05, 0, 0.155), rgba=dark, material="rover_paint",
                       mass=1.0, **_NC))
        rig_mass += 14.0
    m_body = COLONY_MASS[role] - 6 * 4.2 - rig_mass - 4.0
    lamp_x = TC_ROVER_HALF[0] - 0.08 + 0.075
    trim = (r * 0.92, g * 0.92, b * 0.92, 1)
    hull = [
        _cg("box", size=(0.50, 0.24, 0.012), pos=(0, 0, 0.098), rgba=(0.30, 0.31, 0.33, 1), material="metal",
            mass=2.0, **_NC),
        _cg("box", size=(0.52, 0.055, 0.010), pos=(0, COLONY_HALF_TRACK, 0.012), rgba=(r, g, b, 1),
            material="rover_paint", mass=0.4, **_NC),
        _cg("box", size=(0.52, 0.055, 0.010), pos=(0, -COLONY_HALF_TRACK, 0.012), rgba=(r, g, b, 1),
            material="rover_paint", mass=0.4, **_NC),
        _cg("box", size=(0.012, 0.17, 0.05), pos=(0.475, 0, 0.02), rgba=(0.16, 0.16, 0.18, 1), mass=0.2, **_NC),
        _cg("box", size=(0.472, 0.192, 0.012), pos=(0, 0, -0.04), rgba=dark, material="rover_paint", mass=0.2, **_NC),
        _cg("capsule", fromto=(-0.42, 0.25, -0.07, 0.42, 0.25, -0.07), size=(0.022,), rgba=(0.25, 0.25, 0.28, 1),
            mass=0.3, **_NC),
        _cg("capsule", fromto=(-0.42, -0.25, -0.07, 0.42, -0.25, -0.07), size=(0.022,), rgba=(0.25, 0.25, 0.28, 1),
            mass=0.3, **_NC),
        _cg("box", size=(0.010, 0.035, 0.018), pos=(lamp_x, 0.12, 0.03), material="lamp",
            rgba=(0.95, 0.95, 0.85, 1), mass=0.01, **_NC),
        _cg("box", size=(0.010, 0.035, 0.018), pos=(lamp_x, -0.12, 0.03), material="lamp",
            rgba=(0.95, 0.95, 0.85, 1), mass=0.01, **_NC),
    ]
    return f"""
    <body name="{p}_chassis" pos="{x:.4f} {y:.4f} {z:.4f}" euler="0 0 {yaw:.5f}">
      <freejoint name="{p}_free"/>
      <geom name="{p}_body" type="box" size="0.47 0.19 0.085" rgba="{_fmt(trim)}"
            material="rover_paint" friction="0.6 0.02 0.002" mass="{m_body:.2f}"/>
      {"".join(hull)}
      <geom name="{p}_status" type="box" size="0.03 0.13 0.012" pos="-0.40 0 0.118" material="lamp"
            rgba="0.15 0.85 0.35 1" contype="0" conaffinity="0" mass="0.01"/>
      <site name="{p}_imu" pos="0 0 0" size="0.02" rgba="1 1 1 0"/>
      <site name="{p}_drive" pos="0 0 0" size="0.02" rgba="1 1 1 0"/>
      <site name="{p}_lidar" pos="0.50 0 0.06" size="0.02" rgba="0.2 1 0.4 0"/>
      <site name="{p}_cam" pos="0.48 0 0.16" size="0.02" rgba="1 1 1 0" zaxis="1 0 0"/>
      {"".join(rig)}
      {_colony_wheels(p)}
    </body>"""


def _colony_rover_actuators(i: int, role: str) -> str:
    p = f"r{i}"
    out = []
    for side in ("L", "R"):
        for wi in range(3):
            n = f"{p}_w{side}{wi}"
            out.append(f'<velocity name="{n}_act" joint="{n}_j" kv="3" ctrlrange="-12 12" forcelimited="true" '
                       f'forcerange="-8 8"/>')
    out.append(f'<velocity name="{p}_fwd" site="{p}_drive" gear="1 0 0 0 0 0" kv="4000" ctrlrange="-1.2 1.2" '
               f'forcelimited="true" forcerange="{-TC_PUSH_FMAX} {TC_PUSH_FMAX}"/>')
    out.append(f'<velocity name="{p}_lat" site="{p}_drive" gear="0 1 0 0 0 0" kv="4000" ctrlrange="-0.6 0.6" '
               f'forcelimited="true" forcerange="{-TC_LAT_FMAX} {TC_LAT_FMAX}"/>')
    out.append(f'<velocity name="{p}_yaw" site="{p}_drive" gear="0 0 0 0 0 1" kv="900" ctrlrange="-1.0 1.0" '
               f'forcelimited="true" forcerange="{-TC_YAW_TMAX} {TC_YAW_TMAX}"/>')
    if role == "scout":
        out.append(f'<position name="{p}_pan_act" joint="{p}_pan" kp="40" kv="4" ctrlrange="-3.1 3.1"/>')
        out.append(f'<position name="{p}_tilt_act" joint="{p}_tilt" kp="30" kv="3" ctrlrange="-1.25 0.7"/>')
    if role in ("tug", "svc"):
        out.append(f'<position name="{p}_lift_act" joint="{p}_lift" kp="9000" kv="600" ctrlrange="-0.03 {TC_TRUSS_LIFT + 0.08:.3f}" '
                   f'forcelimited="true" forcerange="-900 900"/>')
    if role == "svc":
        for j, kp, kv in (("yaw", 260, 40), ("sh", 700, 70), ("el", 450, 40), ("wr", 140, 8)):
            out.append(f'<position name="{p}_arm_{j}_act" joint="{p}_arm_{j}" kp="{kp}" kv="{kv}" '
                       f'ctrlrange="-3.1 3.1" forcelimited="true" forcerange="-160 160"/>')
    return "\n    ".join(out)


# ---------------------------------------------------------------------------
# Static colony infrastructure (primitives, grounded on the DEM)
# ---------------------------------------------------------------------------

class _Ground:
    """Footprint-aware grounding against the generated colony heightfield (never floating)."""

    def __init__(self, elev01: np.ndarray):
        self.tm = TerrainMap(elev01)

    def zmin(self, x: float, y: float, rx: float = 0.0, ry: float = 0.0) -> float:
        return min(self.tm.height(x + dx, y + dy) for dx in (-rx, 0.0, rx) for dy in (-ry, 0.0, ry))

    def zmax(self, x: float, y: float, rx: float = 0.0, ry: float = 0.0) -> float:
        return self.tm.max_height(x, y, rx, ry)


def _plinth(gr: _Ground, x: float, y: float, rx: float, ry: float, top_dz: float = 0.05,
            rgba=(0.36, 0.35, 0.33, 1)) -> Tuple[str, float]:
    """Regolith-sintered foundation reaching from below the lowest corner to just above the highest."""
    lo, hi = gr.zmin(x, y, rx, ry), gr.zmax(x, y, rx, ry)
    bot, top = lo - 0.10, hi + top_dz
    return (_cg("box", size=(rx, ry, 0.5 * (top - bot)), pos=(x, y, 0.5 * (top + bot)), material="sinter",
                rgba=rgba), top)


def _hab_module_xml(name: str, cx: float, cy: float, gz: float, R: float, hl: float, axis: str,
                    beacons: bool = False) -> str:
    """Ribbed horizontal pressurized module with end domes, gold MLI bands and cradle saddles."""
    cz = gz + R + 0.32
    ax_e = (1.5707963, 0, 0) if axis == "y" else (0, 1.5707963, 0)

    def at(s: float, dz: float = 0.0) -> Tuple[float, float, float]:
        return (cx, cy + s, cz + dz) if axis == "y" else (cx + s, cy, cz + dz)

    dome = (R * 0.98, 0.55 * R, R * 0.98) if axis == "y" else (0.55 * R, R * 0.98, R * 0.98)
    parts = [f'<geom name="{name}_shell" type="cylinder" size="{R} {hl}" pos="{cx:.3f} {cy:.3f} {cz:.3f}" '
             f'euler="{_fmt(ax_e)}" material="hab_shell"/>']
    for sgn in (1, -1):
        parts.append(_cg("ellipsoid", size=dome, pos=at(sgn * hl), material="hab_shell"))
    n_rib = max(3, int(2 * hl / 0.55))
    for k in range(n_rib + 1):
        s = -hl + 2 * hl * k / n_rib
        parts.append(_cg("cylinder", size=(R + 0.03, 0.028), pos=at(s), euler=ax_e, material="metal",
                         rgba=(0.70, 0.71, 0.73, 1), **_NC))
    for s in (-0.55 * hl, 0.0, 0.55 * hl):
        parts.append(_cg("cylinder", size=(R + 0.016, 0.17), pos=at(s), euler=ax_e, material="mli_gold", **_NC))
    for s in (-0.6 * hl, 0.6 * hl):
        c = at(s)
        sz = (R * 0.75, 0.16, 0.20) if axis == "y" else (0.16, R * 0.75, 0.20)
        parts.append(_cg("box", size=sz, pos=(c[0], c[1], gz + 0.12), material="metal", rgba=(0.42, 0.42, 0.45, 1)))
    if axis == "y":
        parts.append(_cg("box", size=(0.02, 0.35, 0.22), pos=(cx + R + 0.005, cy, cz + 0.25),
                         rgba=(0.12, 0.22, 0.38, 1), **_NC))
    else:
        parts.append(_cg("box", size=(0.35, 0.02, 0.22), pos=(cx, cy - R - 0.005, cz + 0.25),
                         rgba=(0.12, 0.22, 0.38, 1), **_NC))
    if beacons:
        for k, s in enumerate((-hl * 0.8, 0.0, hl * 0.8)):
            c = at(s, R + 0.05)
            parts.append(f'<geom name="{name}_beacon_{k}" type="sphere" size="0.075" pos="{_fmt(c)}" '
                         f'material="lamp" rgba="0.55 0.30 0.05 1" contype="0" conaffinity="0"/>')
    return "\n    ".join(parts)


def _tunnel_xml(p0: Tuple[float, float], p1: Tuple[float, float], z: float, r: float = 0.55) -> str:
    """Corrugated pressurized airlock tunnel (alternating ribs) between two module faces (axis x or y)."""
    along_x = abs(p1[1] - p0[1]) < 1e-6
    eul = (0, 1.5707963, 0) if along_x else (1.5707963, 0, 0)
    L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    ux, uy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
    cx, cy = 0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])
    parts = [_cg("cylinder", size=(r, 0.5 * L), pos=(cx, cy, z), euler=eul, material="hab_shell",
                 rgba=(0.78, 0.78, 0.75, 1))]
    n = max(2, int(L / 0.16))
    for k in range(n):
        s = -0.5 * L + (k + 0.5) * L / n
        parts.append(_cg("cylinder", size=(r + (0.06 if k % 2 == 0 else 0.03), 0.035),
                         pos=(cx + ux * s, cy + uy * s, z), euler=eul, material="metal",
                         rgba=(0.66, 0.66, 0.68, 1), **_NC))
    for s in (-0.5 * L + 0.25, 0.5 * L - 0.25):
        parts.append(_cg("cylinder", size=(r + 0.075, 0.12), pos=(cx + ux * s, cy + uy * s, z), euler=eul,
                         material="mli_gold", **_NC))
    # support saddles down to the regolith
    for s in (-0.25 * L, 0.25 * L):
        parts.append(_cg("box", size=(0.12 if along_x else r * 0.7, r * 0.7 if along_x else 0.12, 0.5 * (z - r - TC_BASE) + 0.08),
                         pos=(cx + ux * s, cy + uy * s, 0.5 * (z - r + TC_BASE) - 0.04), material="metal",
                         rgba=(0.42, 0.42, 0.45, 1), **_NC))
    return "\n    ".join(parts)


def _sun_normal_yaw() -> float:
    """Yaw of a vertical panel whose normal faces the low south-pole sun."""
    az = math.radians(SUN_TRAVEL_AZ_DEG)
    return math.atan2(-math.sin(az), -math.cos(az))


def _vsat_xml(k: int, gr: _Ground, x: float, y: float, height: float = 6.6) -> str:
    """Vertical Solar Array Tower: tall mast + deep-blue PV wings facing the raking sun."""
    pl, z0 = _plinth(gr, x, y, 0.75, 0.75)
    yaw = _sun_normal_yaw()
    c, s = math.cos(yaw), math.sin(yaw)
    parts = [pl, _cg("cylinder", size=(0.10, 0.5 * height), pos=(x, y, z0 + 0.5 * height), material="metal",
                     rgba=(0.82, 0.83, 0.86, 1))]
    for a in (0.0, 2.094, 4.189):
        parts.append(_cg("capsule", fromto=(x + 0.70 * math.cos(a), y + 0.70 * math.sin(a), z0, x, y, z0 + 1.6),
                         size=(0.04,), material="metal", rgba=(0.6, 0.6, 0.63, 1), **_NC))
    for zc in (z0 + 0.62 * height, z0 + 0.84 * height):
        for sy in (1, -1):
            ox, oy = -s * sy * 1.32 + 0.08 * c, c * sy * 1.32 + 0.08 * s
            parts.append(_cg("box", size=(0.022, 1.18, 0.62), pos=(x + ox, y + oy, zc), euler=(0.0, -0.10, yaw),
                             material="pv_deep", **_NC))
            parts.append(_cg("box", size=(0.026, 1.22, 0.025), pos=(x + ox, y + oy, zc + 0.63),
                             euler=(0.0, -0.10, yaw), material="radiator", **_NC))
        parts.append(_cg("box", size=(0.04, 2.55, 0.03), pos=(x + 0.05 * c, y + 0.05 * s, zc), euler=(0, 0, yaw),
                         material="metal", rgba=(0.7, 0.7, 0.73, 1), **_NC))
    parts.append(f'<geom name="vsat_{k}_lamp" type="sphere" size="0.07" pos="{x:.3f} {y:.3f} {z0 + height + 0.07:.3f}" '
                 f'material="lamp" rgba="0.9 0.15 0.10 1" contype="0" conaffinity="0"/>')
    return "\n    ".join(parts)


def _fission_plant_xml(gr: _Ground) -> str:
    """Kilopower-style fission surface power unit + umbrella shield + white radiators behind its berm."""
    x, y = TC_FISSION_C
    pl, z0 = _plinth(gr, x, y, 1.6, 1.6)
    parts = [pl,
             _cg("cylinder", size=(0.55, 0.95), pos=(x, y, z0 + 0.95), material="metal", rgba=(0.55, 0.56, 0.6, 1)),
             _cg("cylinder", size=(0.62, 0.06), pos=(x, y, z0 + 1.2), material="mli_gold", **_NC)]
    for k, (rr, dz) in enumerate(((1.55, 2.05), (1.15, 2.16), (0.75, 2.27), (0.40, 2.38))):
        parts.append(_cg("cylinder", size=(rr, 0.055), pos=(x, y, z0 + dz), material="metal",
                         rgba=(0.62 - 0.03 * k, 0.62 - 0.03 * k, 0.65 - 0.03 * k, 1), **_NC))
    parts.append(_cg("cylinder", size=(0.16, 0.45), pos=(x, y, z0 + 2.85), material="metal",
                     rgba=(0.45, 0.46, 0.5, 1), **_NC))
    for k in range(6):
        a = 2 * math.pi * k / 6 + 0.3
        rx_, ry_ = x + 1.55 * math.cos(a), y + 1.55 * math.sin(a)
        parts.append(_cg("box", size=(0.55, 0.018, 0.85), pos=(rx_, ry_, z0 + 3.55), euler=(0, 0, a),
                         material="radiator", **_NC))
        parts.append(_cg("capsule", fromto=(x, y, z0 + 3.1, rx_, ry_, z0 + 3.0), size=(0.03,), material="metal",
                         rgba=(0.6, 0.6, 0.63, 1), **_NC))
    parts.append(_cg("box", size=(0.5, 0.35, 0.3), pos=(x - 1.1, y - 1.0, z0 + 0.3), material="metal",
                     rgba=(0.4, 0.41, 0.44, 1)))
    parts.append(f'<geom name="fission_lamp" type="sphere" size="0.06" pos="{x:.3f} {y:.3f} {z0 + 3.35:.3f}" '
                 f'material="lamp" rgba="0.9 0.6 0.1 1" contype="0" conaffinity="0"/>')
    return "\n    ".join(parts)


def _conduit_xml(gr: _Ground, pts: Sequence[Tuple[float, float]], seg: float = 1.2) -> str:
    """Surface power conduit resting on the regolith (capsule segments following the DEM)."""
    out = []
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        L = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(L / seg))
        for k in range(n):
            a = (x0 + (x1 - x0) * k / n, y0 + (y1 - y0) * k / n)
            b = (x0 + (x1 - x0) * (k + 1) / n, y0 + (y1 - y0) * (k + 1) / n)
            za, zb = gr.tm.height(*a) + 0.04, gr.tm.height(*b) + 0.04
            out.append(_cg("capsule", fromto=(a[0], a[1], za, b[0], b[1], zb), size=(0.045,), material="hv_cable",
                           rgba=(0.30, 0.28, 0.26, 1), **_NC))
            out.append(_cg("box", size=(0.07, 0.10, 0.03), pos=(a[0], a[1], gr.tm.height(*a) + 0.02),
                           euler=(0, 0, math.atan2(y1 - y0, x1 - x0)), material="metal",
                           rgba=(0.5, 0.5, 0.52, 1), **_NC))
    return "\n    ".join(out)


def _isru_xml(gr: _Ground) -> str:
    """ISRU crater-rim facility: regolith hopper, electrolysis frame, O2 / H2 spherical tanks."""
    cx, cy, R = TC_SCOUT_CRATER
    a = math.radians(40.0)
    x, y = cx + (R + 1.2) * math.cos(a), cy + (R + 1.2) * math.sin(a)
    parts = []
    hx, hy = x - 1.6, y + 0.9
    pl, z0 = _plinth(gr, hx, hy, 0.75, 0.75)
    parts.append(pl)
    for sx in (1, -1):
        for sy in (1, -1):
            parts.append(_cg("capsule", fromto=(hx + 0.55 * sx, hy + 0.55 * sy, z0, hx + 0.4 * sx, hy + 0.4 * sy, z0 + 1.1),
                             size=(0.04,), material="metal", rgba=(0.6, 0.6, 0.62, 1), **_NC))
    for k, (hs, dz) in enumerate(((0.25, 1.15), (0.4, 1.35), (0.55, 1.55), (0.62, 1.78))):
        parts.append(_cg("box", size=(hs, hs, 0.11), pos=(hx, hy, z0 + dz), material="metal",
                         rgba=(0.72 - 0.03 * k, 0.70 - 0.03 * k, 0.62, 1)))
    ex, ey = x, y - 0.4
    pl, z1 = _plinth(gr, ex, ey, 0.9, 0.6)
    parts.append(pl)
    for sx in (1, -1):
        for sy in (1, -1):
            parts.append(_cg("capsule", fromto=(ex + 0.8 * sx, ey + 0.5 * sy, z1, ex + 0.8 * sx, ey + 0.5 * sy, z1 + 1.3),
                             size=(0.035,), material="metal", rgba=(0.8, 0.8, 0.82, 1), **_NC))
        parts.append(_cg("capsule", fromto=(ex + 0.8 * sx, ey - 0.5, z1 + 1.3, ex + 0.8 * sx, ey + 0.5, z1 + 1.3),
                         size=(0.03,), material="metal", rgba=(0.8, 0.8, 0.82, 1), **_NC))
    parts.append(_cg("box", size=(0.6, 0.38, 0.35), pos=(ex, ey, z1 + 0.35), material="metal",
                     rgba=(0.45, 0.47, 0.52, 1)))
    parts.append(_cg("box", size=(0.62, 0.40, 0.04), pos=(ex, ey, z1 + 0.72), material="mli_gold", **_NC))
    for dx, dy, rr, mat in ((1.7, 0.5, 0.62, "radiator"), (1.6, -1.1, 0.5, "mli_gold")):
        tx, ty = x + dx, y + dy
        pl, z2 = _plinth(gr, tx, ty, rr * 0.8, rr * 0.8)
        parts.append(pl)
        parts.append(_cg("sphere", size=(rr,), pos=(tx, ty, z2 + rr + 0.25), material=mat))
        parts.append(_cg("cylinder", size=(rr * 0.55, 0.13), pos=(tx, ty, z2 + 0.13), material="metal",
                         rgba=(0.5, 0.5, 0.53, 1), **_NC))
        parts.append(_cg("capsule", fromto=(tx, ty, z2 + rr + 0.25, ex, ey, z1 + 0.5), size=(0.03,), material="metal",
                         rgba=(0.75, 0.75, 0.78, 1), **_NC))
    parts.append(_cg("capsule", fromto=(hx, hy, z0 + 1.0, ex - 0.6, ey, z1 + 0.5), size=(0.05,), material="metal",
                     rgba=(0.6, 0.6, 0.6, 1), **_NC))
    return "\n    ".join(parts)


def _landing_pad_xml(gr: _Ground) -> str:
    x, y = TC_LANDING_C
    z = gr.zmax(x, y, 3.2, 3.2)
    parts = [f'<geom name="landing_pad" type="cylinder" size="4.5 0.03" pos="{x:.3f} {y:.3f} {z + 0.0:.3f}" '
             f'material="sinter" rgba="0.42 0.41 0.38 1" contype="0" conaffinity="0"/>']
    for k in range(24):
        a0, a1 = 2 * math.pi * k / 24, 2 * math.pi * (k + 0.6) / 24
        am = 0.5 * (a0 + a1)
        parts.append(_cg("box", size=(0.5 * 3.9 * (a1 - a0), 0.06, 0.004),
                         pos=(x + 3.9 * math.cos(am), y + 3.9 * math.sin(am), z + 0.032),
                         euler=(0, 0, am + 0.5 * math.pi), material="bay_paint", **_NC))
    for k, a in enumerate((45, 135, 225, 315)):
        bx, by = x + 4.8 * math.cos(math.radians(a)), y + 4.8 * math.sin(math.radians(a))
        bz = gr.zmin(bx, by, 0.1, 0.1)
        parts.append(_cg("cylinder", size=(0.05, 0.32), pos=(bx, by, bz + 0.25), material="metal",
                         rgba=(0.7, 0.7, 0.72, 1)))
        parts.append(f'<geom name="lpad_beacon_{k}" type="sphere" size="0.09" pos="{bx:.3f} {by:.3f} {bz + 0.64:.3f}" '
                     f'material="lamp" rgba="0.9 0.5 0.1 1" contype="0" conaffinity="0"/>')
    return "\n    ".join(parts)


def _charging_hub_xml(zp: float) -> str:
    """Colony Charging & Comms Hub: power bus, charging bay, ORU rack, cable terminal, dish antenna."""
    parts = []
    bx, by = -1.6, -12.8
    parts.append(_cg("box", size=(0.35, 0.9, 0.55), pos=(bx, by, zp + 0.5), material="metal",
                     rgba=(0.52, 0.53, 0.56, 1)))
    parts.append(_cg("box", size=(0.36, 0.91, 0.04), pos=(bx, by, zp + 1.07), material="mli_gold", **_NC))
    for k in range(3):
        parts.append(f'<geom name="hub_lamp_{k}" type="box" size="0.01 0.05 0.03" '
                     f'pos="{bx + 0.36:.3f} {by - 0.5 + 0.5 * k:.3f} {zp + 0.85:.3f}" material="lamp" '
                     f'rgba="0.2 0.9 0.4 1" contype="0" conaffinity="0"/>')
    px, py, _ = TC_BAY_POSE
    for sy in (1, -1):
        parts.append(_cg("box", size=(0.85, 0.035, 0.003), pos=(px, py + sy * 0.55, zp + 0.012),
                         material="bay_paint", **_NC))
    parts.append(_cg("box", size=(0.035, 0.59, 0.003), pos=(px + 0.85, py, zp + 0.012), material="bay_paint", **_NC))
    cpx = px - 0.88
    parts.append(_cg("box", size=(0.09, 0.14, 0.42), pos=(cpx, py, zp + 0.42), material="metal",
                     rgba=(0.6, 0.62, 0.66, 1), **_NC))
    parts.append(f'<geom name="bay_charger_lamp" type="box" size="0.012 0.08 0.02" '
                 f'pos="{cpx + 0.1:.3f} {py:.3f} {zp + 0.72:.3f}" material="lamp" rgba="0.3 0.25 0.05 1" '
                 f'contype="0" conaffinity="0"/>')
    parts.append(_cg("capsule", fromto=(cpx, py, zp + 0.05, bx + 0.35, by + 0.6, zp + 0.05), size=(0.03,),
                     material="hv_cable", rgba=(0.3, 0.28, 0.26, 1), **_NC))
    (ax_, ay_), (_, by_) = TC_RACK_SLOTS
    rx, ry = ax_, 0.5 * (ay_ + by_)
    shelf = zp + RACK_SHELF_DZ
    for sx in (1, -1):
        for sy in (1, -1):
            parts.append(_cg("box", size=(0.025, 0.025, 0.5 * RACK_SHELF_DZ), pos=(rx + sx * 0.18, ry + sy * 0.48,
                                                                               zp + 0.5 * RACK_SHELF_DZ),
                             material="metal", rgba=(0.55, 0.56, 0.6, 1), **_NC))
    parts.append(_cg("box", size=(0.21, 0.52, 0.02), pos=(rx, ry, shelf - 0.02), material="metal",
                     rgba=(0.35, 0.36, 0.4, 1), **_NC))
    for k, (sx_, sy_) in enumerate(TC_RACK_SLOTS):
        parts.append(_cg("box", size=(0.16, 0.19, 0.006), pos=(sx_, sy_, shelf + 0.003), material="metal",
                         rgba=(0.22, 0.23, 0.26, 1), **_NC))
        parts.append(f'<geom name="rack_lamp_{k}" type="box" size="0.012 0.06 0.02" '
                     f'pos="{sx_ + 0.2:.3f} {sy_:.3f} {shelf + 0.03:.3f}" material="lamp" rgba="0.3 0.25 0.05 1" '
                     f'contype="0" conaffinity="0"/>')
    tx, ty = TC_HUB_TERMINAL
    parts.append(_cg("box", size=(0.2, 0.2, 0.22), pos=(tx, ty - 0.25, zp + 0.22), material="metal",
                     rgba=(0.5, 0.5, 0.53, 1)))
    parts.append(f'<geom name="hub_terminal_lamp" type="box" size="0.05 0.012 0.02" '
                 f'pos="{tx:.3f} {ty - 0.04:.3f} {zp + 0.36:.3f}" material="lamp" rgba="0.9 0.6 0.1 1" '
                 f'contype="0" conaffinity="0"/>')
    parts.append(_cg("capsule", fromto=(tx, ty - 0.45, zp + 0.05, bx, by + 0.9, zp + 0.05), size=(0.035,),
                     material="hv_cable", rgba=(0.3, 0.28, 0.26, 1), **_NC))
    dx, dy = -5.4, -13.9
    parts.append(_cg("cylinder", size=(0.18, 0.9), pos=(dx, dy, zp + 0.9), material="metal",
                     rgba=(0.7, 0.7, 0.72, 1)))
    parts.append(_cg("box", size=(0.5, 0.5, 0.06), pos=(dx, dy, zp + 0.04), material="metal",
                     rgba=(0.45, 0.45, 0.48, 1)))
    parts.append(_cg("ellipsoid", size=(0.95, 0.95, 0.22), pos=(dx + 0.10, dy - 0.05, zp + 2.05),
                     euler=(0.35, 0.95, 0.0), material="radiator", **_NC))
    parts.append(_cg("capsule", fromto=(dx + 0.1, dy - 0.05, zp + 2.05, dx + 0.75, dy - 0.32, zp + 2.6),
                     size=(0.025,), material="metal", rgba=(0.6, 0.6, 0.62, 1), **_NC))
    parts.append(_cg("cylinder", size=(0.04, 1.8), pos=(bx - 0.8, by - 1.3, zp + 1.8), material="metal",
                     rgba=(0.75, 0.75, 0.78, 1)))
    parts.append(f'<geom name="comms_lamp" type="sphere" size="0.06" pos="{bx - 0.8:.3f} {by - 1.3:.3f} '
                 f'{zp + 3.66:.3f}" material="lamp" rgba="0.9 0.15 0.1 1" contype="0" conaffinity="0"/>')
    return "\n    ".join(parts)


def _habitat_b_site_xml(zp: float) -> str:
    """Habitat B foundation pad, sector corner markers, spoil zone cones, receptacle pedestal, footings."""
    parts = []
    px, py = TC_PAD_C
    parts.append(f'<geom name="habB_pad" type="cylinder" size="{TC_PAD_R} 0.006" pos="{px} {py} {zp + 0.006:.3f}" '
                 f'material="sinter" contype="0" conaffinity="0"/>')
    for k in range(4):
        a = math.pi / 4 + k * math.pi / 2
        parts.append(_cg("box", size=(0.25, 0.04, 0.003), pos=(px + (TC_PAD_R - 0.35) * math.cos(a),
                                                                py + (TC_PAD_R - 0.35) * math.sin(a), zp + 0.014),
                         euler=(0, 0, a), material="bay_paint", **_NC))
    sx, sy = TC_SECTOR_C
    h = TC_SECTOR_HALF
    for cx_, cy_ in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        x0, y0 = sx + cx_ * h, sy + cy_ * h
        parts.append(_cg("box", size=(0.6, 0.05, 0.003), pos=(x0 - cx_ * 0.6, y0, zp + 0.012), material="bay_paint", **_NC))
        parts.append(_cg("box", size=(0.05, 0.6, 0.003), pos=(x0, y0 - cy_ * 0.6, zp + 0.012), material="bay_paint", **_NC))
        parts.append(_cg("cylinder", size=(0.05, 0.3), pos=(x0, y0, zp + 0.3), rgba=(0.95, 0.45, 0.1, 1), **_NC))
    ox, oy = TC_SPOIL_C
    hx, hy = TC_SPOIL_HALF
    for cx_, cy_ in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        x0, y0 = ox + cx_ * (hx + 0.3), oy + cy_ * (hy + 0.3)
        parts.append(_cg("cylinder", size=(0.13, 0.02), pos=(x0, y0, zp + 0.02), rgba=(0.95, 0.45, 0.1, 1), **_NC))
        parts.append(_cg("cylinder", size=(0.07, 0.17), pos=(x0, y0, zp + 0.19), rgba=(0.95, 0.45, 0.1, 1), **_NC))
        parts.append(_cg("cylinder", size=(0.072, 0.03), pos=(x0, y0, zp + 0.24), rgba=(0.95, 0.95, 0.95, 1), **_NC))
    qx, qy = TC_PEDESTAL
    parts.append(_cg("box", size=(0.13, 0.13, 0.42), pos=(qx, qy, zp + 0.42), material="metal",
                     rgba=(0.58, 0.6, 0.64, 1), **_NC))
    parts.append(_cg("box", size=(0.135, 0.135, 0.03), pos=(qx, qy, zp + 0.86), material="mli_gold", **_NC))
    parts.append(_cg("cylinder", size=(0.085, 0.02), pos=(qx + 0.14, qy, zp + TC_SOCKET_DZ), euler=(0, 1.5707963, 0),
                     material="metal", rgba=(0.25, 0.25, 0.28, 1), **_NC))
    parts.append(_cg("cylinder", size=(0.05, 0.022), pos=(qx + 0.15, qy, zp + TC_SOCKET_DZ), euler=(0, 1.5707963, 0),
                     rgba=(0.05, 0.05, 0.06, 1), **_NC))
    parts.append(f'<geom name="habB_socket_lamp" type="sphere" size="0.045" pos="{qx:.3f} {qy:.3f} {zp + 0.94:.3f}" '
                 f'material="lamp" rgba="0.55 0.30 0.05 1" contype="0" conaffinity="0"/>')
    hbx, hby = TC_HAB_B_C
    parts.append(_cg("capsule", fromto=(qx - 0.13, qy, zp + 0.04, hbx + TC_HAB_B_R - 0.2, hby - TC_HAB_B_HL + 0.3,
                                        zp + 0.04), size=(0.04,), material="hv_cable", rgba=(0.3, 0.28, 0.26, 1), **_NC))
    gx, gy = TC_TRUSS_GOAL
    for s in (-2.35, 2.35):
        parts.append(_cg("box", size=(0.35, 0.55, 0.008), pos=(gx + s, gy, zp + 0.008), material="sinter",
                         rgba=(0.33, 0.32, 0.30, 1), **_NC))
    tx, ty = TC_TRUSS_START
    for s in (-1, 1):
        parts.append(_cg("box", size=(3.6, 0.035, 0.003), pos=(tx, ty + s * 0.75, zp + 0.012), material="bay_paint",
                         **_NC))
    return "\n    ".join(parts)


# ---------------------------------------------------------------------------
# Dynamic / kinematic props
# ---------------------------------------------------------------------------

def _boulder_xml(x: float, y: float, z: float) -> str:
    """3x-rover-scale faceted monolith: composite boxes + ellipsoid cap, flat skid base, ~1.2 t."""
    hx, hy, _ = TC_BOULDER_HALF
    common = (f'contype="3" conaffinity="3" priority="2" friction="{TC_BOULDER_MU} 0.01 0.001" '
              f'material="basalt"')
    cols = ("0.30 0.29 0.28 1", "0.27 0.265 0.255 1", "0.33 0.32 0.30 1", "0.25 0.245 0.24 1")
    g = [
        f'<geom name="boulder_core" type="box" size="{hx} {hy} 0.60" pos="0 0 0.60" rgba="{cols[0]}" mass="720" {common}/>',
        f'<geom name="boulder_top" type="box" size="{hx - 0.18:.3f} {hy - 0.20:.3f} 0.36" pos="0.05 -0.04 1.36" '
        f'euler="0.10 -0.08 0.12" rgba="{cols[1]}" mass="220" {common}/>',
        f'<geom name="boulder_cap" type="ellipsoid" size="{hx - 0.30:.3f} {hy - 0.35:.3f} 0.30" pos="-0.05 0.08 1.52" '
        f'euler="0.05 0.12 0.4" rgba="{cols[2]}" mass="110" {common}/>',
    ]
    facets = [((0.55, 0.95, 0.95), (0.42, 0.65, 0.42), (0.35, 0.30, 0.55)),
              ((-0.50, -0.90, 1.05), (0.40, 0.55, 0.35), (-0.30, 0.25, 0.9)),
              ((0.70, -0.85, 1.10), (0.38, 0.50, 0.30), (0.25, -0.35, -0.5)),
              ((-0.55, 0.85, 1.15), (0.35, 0.45, 0.30), (-0.2, -0.3, 0.7)),
              ((0.85, 0.10, 0.85), (0.30, 0.80, 0.40), (0.0, 0.35, 0.15))]
    for k, (pos, size, eul) in enumerate(facets):
        g.append(f'<geom name="boulder_f{k}" type="box" size="{_fmt(size)}" pos="{_fmt(pos)}" euler="{_fmt(eul)}" '
                 f'rgba="{cols[(k + 1) % 4]}" mass="30" {common}/>')
    return f"""
    <body name="boulder" pos="{x:.4f} {y:.4f} {z:.4f}">
      <freejoint name="boulder_free"/>
      {"".join(g)}
      <site name="boulder_top_site" pos="0 0 1.95" size="0.03" rgba="1 1 1 0"/>
    </body>"""


def _berm_rocks_xml(zp: float) -> str:
    hx, hy, hz = BERM_ROCK_HALF
    out = []
    com = 'contype="3" conaffinity="3" priority="2" friction="0.6 0.01 0.001" material="basalt"'
    for k, (x, y, yaw) in enumerate(colony_rock_layout()):
        gcol = 0.26 + 0.025 * (k % 4)
        rgba = f"{gcol + 0.01:.3f} {gcol:.3f} {gcol - 0.012:.3f} 1"
        out.append(
            f'<body name="bermrock_{k}" pos="{x:.4f} {y:.4f} {zp + hz + 0.003:.4f}" euler="0 0 {yaw:.4f}">'
            f'<freejoint name="bermrock_{k}_free"/>'
            f'<geom name="bermrock_{k}_g" type="box" size="{hx} {hy} {hz}" rgba="{rgba}" mass="26" {com}/>'
            f'<geom type="ellipsoid" size="{hx * 0.85:.3f} {hy * 0.8:.3f} {hz * 0.75:.3f}" pos="0.02 -0.01 {hz * 0.55:.3f}" '
            f'euler="0.2 0.1 0.5" rgba="{rgba}" mass="5" {com}/>'
            f"</body>"
        )
    return "\n    ".join(out)


def _truss_xml(x: float, y: float, z: float) -> str:
    """Long multi-panel solar-array truss: pins at +/-TC_TRUSS_PIN, body hangs below them (pendulum-stable)."""
    L = TC_TRUSS_LEN / 2.0
    steel = (0.85, 0.86, 0.88, 1)
    lace = (0.75, 0.76, 0.78, 1)
    parts = []
    for sy in (1, -1):
        parts.append(_cg("capsule", fromto=(-L + 0.25, sy * 0.21, -0.14, L - 0.25, sy * 0.21, -0.14), size=(0.03,),
                         material="metal", rgba=steel, mass=7.0, **_NC))
    parts.append(_cg("capsule", fromto=(-L + 0.25, 0, -0.50, L - 0.25, 0, -0.50), size=(0.032,), material="metal",
                     rgba=steel, mass=8.0, **_NC))
    n = 12
    step = (2 * L - 0.5) / n
    for k in range(n + 1):
        xk = -L + 0.25 + step * k
        xb = xk + (0.5 * step if k < n else -0.5 * step) * (1 if k % 2 == 0 else -1)
        xb = min(max(xb, -L + 0.25), L - 0.25)
        for sy in (1, -1):
            parts.append(_cg("capsule", fromto=(xk, sy * 0.21, -0.14, xb, 0, -0.50), size=(0.012,), material="metal",
                             rgba=lace, mass=0.15, **_NC))
        parts.append(_cg("capsule", fromto=(xk, 0.21, -0.14, xk, -0.21, -0.14), size=(0.01,), material="metal",
                         rgba=lace, mass=0.1, **_NC))
    for k in range(5):
        xk = -L + 0.75 + k * (2 * L - 1.5) / 4
        parts.append(_cg("box", size=(0.30, 0.40, 0.012), pos=(xk, 0, -0.06), euler=(0.18, 0, 0), material="pv_deep",
                         mass=4.0, **_NC))
        parts.append(_cg("box", size=(0.31, 0.41, 0.006), pos=(xk, 0, -0.078), euler=(0.18, 0, 0), material="radiator",
                         mass=0.5, **_NC))
        parts.append(f'<geom name="truss_led_{k}" type="box" size="0.04 0.02 0.015" pos="{xk:.3f} 0.235 -0.13" '
                     f'material="lamp" rgba="0.35 0.22 0.05 1" contype="0" conaffinity="0" mass="0.01"/>')
    for sx in (1, -1):
        parts.append(_cg("box", size=(0.18, 0.11, 0.22), pos=(sx * (L - 0.18), 0, -0.30), material="metal",
                         rgba=(0.45, 0.46, 0.50, 1), mass=2.5, **_NC))
        parts.append(_cg("capsule", fromto=(sx * (L - 0.05), 0, -0.10, sx * TC_TRUSS_PIN, 0, 0), size=(0.035,),
                         material="metal", rgba=(0.45, 0.46, 0.50, 1), mass=0.3, **_NC))
        parts.append(_cg("cylinder", size=(0.03, 0.13), pos=(sx * TC_TRUSS_PIN, 0, 0), euler=(1.5707963, 0, 0),
                         material="metal", rgba=(0.3, 0.3, 0.33, 1), mass=0.2, **_NC))
    foot_z = -TRUSS_PIN_H
    for k, sx in enumerate((-1, 1)):
        lx = sx * (L - 1.05)
        for sy in (1, -1):
            parts.append(_cg("capsule", fromto=(lx, sy * 0.21, -0.50, lx, sy * 0.36, foot_z + 0.06), size=(0.025,),
                             material="metal", rgba=(0.55, 0.56, 0.6, 1), mass=0.8, **_NC))
        parts.append(f'<geom name="truss_skid_{k}" type="box" size="0.16 0.46 0.03" '
                     f'pos="{lx:.3f} 0 {foot_z + 0.03:.4f}" material="metal" rgba="0.45 0.46 0.5 1" '
                     f'friction="0.9 0.02 0.002" mass="3.0"/>')
    return f"""
    <body name="truss" pos="{x:.4f} {y:.4f} {z:.4f}">
      <joint name="truss_free" type="free" damping="1.5"/>
      {"".join(parts)}
      <site name="truss_pin_w" pos="{-TC_TRUSS_PIN} 0 0" size="0.03" rgba="1 1 1 0"/>
      <site name="truss_pin_e" pos="{TC_TRUSS_PIN} 0 0" size="0.03" rgba="1 1 1 0"/>
    </body>"""


def _mocap_props_xml() -> str:
    """Kinematic (mocap) battery ORUs, cable head / plug and cable beads (no contacts, zero drop-in)."""
    hx, hy, hz = ORU_HALF
    out = []
    for name, lamp in (("oru_a", "0.85 0.25 0.10 1"), ("oru_b", "0.20 0.90 0.40 1")):
        out.append(
            f'<body name="{name}" mocap="true" pos="0 0 -5">'
            f'<geom name="{name}_g" type="box" size="{hx} {hy} {hz}" material="metal" rgba="0.20 0.21 0.24 1" '
            f'contype="0" conaffinity="0"/>'
            f'<geom type="box" size="{hx + 0.004:.3f} {hy + 0.004:.3f} 0.02" pos="0 0 {hz - 0.03:.3f}" '
            f'material="mli_gold" contype="0" conaffinity="0"/>'
            f'<geom name="{name}_lamp" type="box" size="0.09 0.025 0.012" pos="0 0 {hz + 0.012:.3f}" material="lamp" '
            f'rgba="{lamp}" contype="0" conaffinity="0"/>'
            f'<geom type="box" size="0.02 0.11 0.02" pos="0 0 {hz + 0.035:.3f}" material="metal" '
            f'rgba="0.6 0.6 0.62 1" contype="0" conaffinity="0"/>'
            f'<site name="{name}_handle" pos="0 0 {ORU_HANDLE_DZ:.3f}" size="0.02" rgba="1 1 1 0"/>'
            f'</body>'
        )
    out.append('<body name="cable_head" mocap="true" pos="0 0 -5">'
               '<geom type="box" size="0.05 0.05 0.06" material="metal" rgba="0.3 0.3 0.33 1" '
               'contype="0" conaffinity="0"/>'
               '<site name="cable_head_s" pos="0 0 0" size="0.02" rgba="1 1 1 0"/></body>')
    for k in range(TC_N_BEADS):
        out.append(f'<body name="bead_{k}" mocap="true" pos="0 0 -5">'
                   f'<site name="bead_{k}_s" pos="0 0 0" size="0.02" rgba="1 1 1 0"/></body>')
    out.append('<body name="cable_plug" mocap="true" pos="0 0 -5">'
               '<geom name="cable_plug_g" type="cylinder" size="0.045 0.07" euler="0 1.5707963 0" material="metal" '
               'rgba="0.95 0.55 0.10 1" contype="0" conaffinity="0"/>'
               '<geom type="cylinder" size="0.03 0.03" pos="-0.09 0 0" euler="0 1.5707963 0" rgba="0.1 0.1 0.1 1" '
               'contype="0" conaffinity="0"/>'
               '<site name="cable_plug_s" pos="-0.10 0 0" size="0.02" rgba="1 1 1 0"/></body>')
    return "\n    ".join(out)


def _colony_scatter_rocks(rng: np.random.Generator, gr: _Ground, keep_clear, n_rocks: int = 26) -> str:
    chunks, placed, attempts = [], 0, 0
    while placed < n_rocks and attempts < 800:
        attempts += 1
        x = float(rng.uniform(-TERRAIN_HALF_X + 4, TERRAIN_HALF_X - 4))
        y = float(rng.uniform(-TERRAIN_HALF_Y + 4, TERRAIN_HALF_Y - 4))
        if any(abs(x - cx) < hx + 2.5 and abs(y - cy) < hy + 2.5 for cx, cy, hx, hy in keep_clear):
            continue
        kind = int(rng.integers(0, 2))
        dims = tuple(float(v) for v in rng.uniform(0.35, 1.0, size=3))
        z = gr.zmin(x, y, dims[0] * 0.6, dims[1] * 0.6) + 0.35 * dims[2]
        chunks.append(_rock_body_xml(placed, x, y, z, float(rng.uniform(0, math.pi)), kind, dims))
        placed += 1
    return "\n".join(chunks)


COLONY_EXTRA_ASSETS = """
    <material name="mli_gold" rgba="0.80 0.62 0.20 1" specular="0.40" shininess="0.50" reflectance="0.02"/>
    <material name="radiator" rgba="0.90 0.91 0.93 1" specular="0.20" shininess="0.30"/>
    <material name="pv_deep" rgba="0.05 0.10 0.34 1" specular="0.60" shininess="0.85" reflectance="0.05"/>
    <material name="rover_paint" rgba="1 1 1 1" specular="0.16" shininess="0.25"/>
    <material name="hv_cable" rgba="0.95 0.42 0.06 1" specular="0.15" shininess="0.25"/>
    <material name="sinter" rgba="0.39 0.375 0.35 1" specular="0.02" shininess="0.04"/>"""

# Graded colony plains (cx, cy, hx, hy, blend) baked into the DEM
COLONY_FLAT = (
    (0.5, 0.5, 10.0, 10.0, 4.0),        # Construction Sector B + grader lanes + spoil zone
    (-15.0, 2.0, 7.0, 8.0, 4.0),        # existing pressurized habitat cluster
    (1.0, -11.0, 12.5, 3.5, 4.0),       # Charging & Comms Hub, Staging Yard, truss route
    (TC_LANDING_C[0], TC_LANDING_C[1], 5.2, 5.2, 4.0),
    (TC_FISSION_C[0], TC_FISSION_C[1], 3.0, 3.0, 3.0),
)
COLONY_VSATS = ((-16.5, -10.0), (13.8, -17.0), (21.0, 7.0))


def _arc_segments(cx, cy, r, a0, a1, n):
    pts = [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)),
            cy + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]
    return [(pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]) for k in range(n)]


def colony_static_berms() -> List[Tuple[float, float, float, float]]:
    """Landing-pad horseshoe blast berm (open to the NE) + fission-plant shield berm (colony side)."""
    lx, ly = TC_LANDING_C
    fx, fy = TC_FISSION_C
    berms = _arc_segments(lx, ly, 6.8, 95.0, 355.0, 13)
    berms += _arc_segments(fx, fy, 4.6, -15.0, 115.0, 7)
    return berms


def build_colony_world(rng: np.random.Generator) -> ScenarioWorld:
    """Scenario C - established south-pole colony + 7-robot heterogeneous construction swarm."""
    zp = TC_BASE
    berms = colony_static_berms()
    cx, cy, R = TC_SCOUT_CRATER
    craters = [(cx, cy, R, 0.85, 0.62, 1.45)]
    elevation = generate_colony_heightfield(HFIELD_NROW, HFIELD_NCOL, rng, zp, COLONY_FLAT, berms, craters)
    gr = _Ground(elevation)
    keep = [(r[0], r[1], r[2] + 1.0, r[3] + 1.0) for r in COLONY_FLAT] + [(cx, cy, R + 4.0, R + 4.0)]
    keep += [(x, y, 2.0, 2.0) for x, y in COLONY_VSATS]
    rocks = _colony_scatter_rocks(rng, gr, keep)

    hbx, hby = TC_HAB_B_C
    hax, hay = TC_HAB_A_C
    hab = [
        _hab_module_xml("habB", hbx, hby, zp, TC_HAB_B_R, TC_HAB_B_HL, "y", beacons=True),
        _hab_module_xml("habA1", hax, hay, zp, 1.35, 2.4, "y"),
        _hab_module_xml("habA2", -13.6, 7.6, zp, 1.3, 2.2, "x"),
        _tunnel_xml((hax + 1.30, 0.0), (hbx - TC_HAB_B_R + 0.05, 0.0), zp + 1.45, 0.55),
        _tunnel_xml((hax, hay + 2.9), (hax, 7.6 - 1.25), zp + 1.45, 0.5),
        _cg("ellipsoid", size=(1.9, 1.9, 1.45), pos=(-19.6, 2.6, zp), material="hab_shell",
            rgba=(0.82, 0.81, 0.77, 1)),
        _cg("cylinder", size=(1.86, 0.10), pos=(-19.6, 2.6, zp + 0.55), material="mli_gold", **_NC),
        _tunnel_xml((-17.85, 1.5), (hax - 1.30, 1.5), zp + 0.85, 0.45),
    ]
    vsats = [_vsat_xml(k, gr, x, y) for k, (x, y) in enumerate(COLONY_VSATS)]
    conduit = _conduit_xml(gr, [(TC_FISSION_C[0] + 1.6, TC_FISSION_C[1] + 0.6), (-12.0, -15.0), (-1.6, -13.7)])
    props = [_boulder_xml(TC_PAD_C[0], TC_PAD_C[1], zp + 0.003), _berm_rocks_xml(zp),
             _truss_xml(TC_TRUSS_START[0], TC_TRUSS_START[1], zp + TRUSS_PIN_H + 0.002), _mocap_props_xml()]

    bodies, acts, sens = [], [], []
    for i, ((x, y, yaw), role) in enumerate(zip(TC_SPAWNS, TC_ROVER_ROLES)):
        bodies.append(_colony_rover_xml(i, role, x, y, zp + TC_RIDE_H + 0.004, yaw))
        acts.append(_colony_rover_actuators(i, role))
        sens.append(_rover_sensors_only(i))
    lights = (
        f'<light name="bay_light" mode="fixed" pos="{TC_BAY_POSE[0] + 0.6:.3f} {TC_BAY_POSE[1] - 2.2:.3f} {zp + 3.2:.3f}" '
        f'dir="-0.15 0.55 -0.8" diffuse="0.50 0.49 0.45" specular="0.05 0.05 0.05" cutoff="40" exponent="8" '
        f'castshadow="false"/>'
        f'<light name="habB_light" mode="fixed" pos="{TC_PEDESTAL[0] + 1.8:.3f} {TC_PEDESTAL[1] - 1.2:.3f} {zp + 3.0:.3f}" '
        f'dir="-0.5 0.3 -0.8" diffuse="0.42 0.42 0.40" specular="0 0 0" cutoff="38" exponent="8" castshadow="false"/>'
    )
    tendon_sites = ['<site site="cable_head_s"/>'] + [f'<site site="bead_{k}_s"/>' for k in range(TC_N_BEADS)] \
        + ['<site site="cable_plug_s"/>']
    xml = (
        _scene_header("visor_scenario_c_colony", COLONY_EXTRA_ASSETS)
        + f"""
  <worldbody>
    {_sun_xml()}
    {lights}
    {"".join(hab)}
    {_habitat_b_site_xml(zp)}
    {_charging_hub_xml(zp)}
    {_landing_pad_xml(gr)}
    {_fission_plant_xml(gr)}
    {conduit}
    {_isru_xml(gr)}
    {"".join(vsats)}
    {rocks}
    {"".join(props)}
    {"".join(bodies)}
  </worldbody>
  <equality>
    <!-- Cradle pins: ball-joint connects (pins sit above the truss COM -> pendulum-stable roll) -->
    <connect name="truss_cradle_svc" body1="truss" body2="r6_cradle" anchor="{-TC_TRUSS_PIN} 0 0" active="false" solref="0.04 1"/>
    <connect name="truss_cradle_tug" body1="truss" body2="r5_cradle" anchor="{TC_TRUSS_PIN} 0 0" active="false" solref="0.04 1"/>
  </equality>
  <tendon>
    <!-- High-voltage surface power cable: Power Hub terminal -> laid beads -> tug_1 spool / plug -->
    <spatial name="power_cable" width="0.03" material="hv_cable">
      {"".join(tendon_sites)}
    </spatial>
  </tendon>
  <actuator>
    {"".join(acts)}
  </actuator>
  <sensor>
    {"".join(sens)}
  </sensor>
</mujoco>
"""
    )
    cam = CameraState(np.array([0.2, -1.0, zp + 0.8]), 26.0, 118.0, -32.0)
    return ScenarioWorld("colony", xml, elevation, len(TC_SPAWNS), cam, berms=berms,
                         rover_spawns=list(TC_SPAWNS), pad_level=zp)
