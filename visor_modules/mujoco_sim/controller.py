"""
MuJoCo sensing (mj_ray, IMU, tendon force), grounding pre-settle, fleet
controller, Scenario A/B rigs, scripted demos, and the VisorSim core loop.
"""

from __future__ import annotations

import collections
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import mujoco
except ImportError as exc:  # pragma: no cover
    raise SystemExit("MuJoCo is required. Install with: pip install mujoco numpy") from exc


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
    TC_BATT_LOW, TC_N_PHASES, TC_PHASE_TITLES, TC_ROVER_NAMES, TC_ROVER_ROLES, TC_WHEEL_R,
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

from visor_modules.affordances import AffordancePlanner
from visor_modules.comms import CommandDelayBuffer
from visor_modules.dynamics import (
    MaxonECi52,
    Forecaster,
    _segment_distance,
    predict_docking_alignment,
    predict_pendulum,
    predict_trailer_kinematic,
    predict_trajectory_kinematic,
    random_waypoint,
)
from visor_modules.logging_io import (
    RolloutRecorder,
    TrialTracker,
    append_trial_row,
)
from visor_modules.state import (
    CameraState,
    OperatorInput,
    RoverState,
    SimSettings,
)
from visor_modules.mujoco_sim.scenarios import (
    build_crane_world,
    build_trailer_world,
    build_wander_world,
    crane_tip_offset,
    export_scene_manifest,
)
from visor_modules.mujoco_sim.colony import BREAKAWAY_N, KEEPOUT_R, ColonyFleet, ColonySystem
from visor_modules.mujoco_sim.colony_world import build_colony_world
from visor_modules.mujoco_sim.terrain import (
    TerrainMap,
    generate_heightfield,
    generate_regolith_texture,
    load_external_dem,
)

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


def make_bridge(kind: str = "none", endpoint: Optional[str] = None, seed: int = 0, **opts):
    """
    ``--bridge none|ros2|stp``. Optional transports are imported lazily so the
    default run never touches rclpy / sockets; any failure degrades to ``none``.
    ``opts`` are forwarded to the transport (``stp``: ``cmd_port``).
    """
    kind = (kind or "none").lower()
    if kind == "none":
        return _NullBridge()
    try:
        from visor_modules.bridges import create_bridge
        return create_bridge(kind, endpoint=endpoint, seed=seed, **opts)
    except Exception as exc:
        print(f"[VISOR] --bridge {kind} unavailable ({exc}); continuing standalone (--bridge none)")
        return _NullBridge()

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
        elif self.scenario == "colony":
            world = build_colony_world(rng)
        else:
            raise ValueError(f"unknown scenario {self.scenario!r}")
        self.world = world
        self.model = mujoco.MjModel.from_xml_string(world.xml)
        if settings.dem_manifest:  # shared STP / exported DEM replaces the procedural heightfield
            world.elevation = load_external_dem(settings.dem_manifest)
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

        variants = {"wander": ["std"] * 3, "trailer": ["tractor"], "crane": ["carrier"],
                    "colony": [f"colony_{r}" for r in TC_ROVER_ROLES]}[self.scenario]
        self.fleet = FleetController(world.n_rovers, rng, variants)
        self.fleet.set_latency(settings.latency_s)
        self.fleet.bind(self.model)
        self._settle_static_geometry()
        self.colony: Optional[ColonySystem] = None
        if self.scenario == "colony":
            self._bind_colony(settings.colony_phase)
        else:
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
        self.demo_active = settings.auto_demo and self.scenario in ("trailer", "crane", "colony")
        self.demo_t0 = 0.0
        self.demo_phase = ""
        self.demo_vw: Optional[Tuple[float, float]] = None
        self.demo_state = DemoState()
        self.rays_on = True
        self.renderer_view = "fwd"
        self.overlay_ms = 0.0
        self.pendulum_ms = 0.0
        stp_opts = {"cmd_port": settings.stp_cmd_port} if settings.bridge == "stp" else {}
        self.bridge = make_bridge(settings.bridge, settings.bridge_endpoint, settings.seed, **stp_opts)
        self.bridge_cmd: Optional[OperatorInput] = None
        # Hybrid backend: stream STPFramePackets when the active bridge can (--bridge stp only)
        self.stp_stream = hasattr(self.bridge, "publish_frame")
        self._stp_builder = None
        self._stp_period = 1.0 / float(np.clip(settings.stp_rate_hz, 20.0, 50.0))
        self._stp_next_t = 0.0
        default_mode = "AUTO" if self.scenario == "wander" else ("DEMO" if self.demo_active else "HOLD")
        for r in self.fleet.rovers:
            r.cmd.mode = default_mode

        self.motors = ([MaxonECi52(gear=50.0, eta=0.80) for _ in self.fleet.rovers] if self.colony is None
                       else self.colony.motors)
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
        self.planner = AffordancePlanner()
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
        if self.colony is not None:
            self.colony.hold_ctrl(d)
        if self.crane is not None:
            c = self.crane
            d.ctrl[c.a_yaw], d.ctrl[c.a_pitch], d.ctrl[c.a_hoist] = c.yaw_target, c.pitch_target, c.cable
        for _ in range(int(round(SETTLE_S / PHYS_DT))):
            mujoco.mj_step(m, d)
        for r in self.fleet.rovers:  # bleed residual settling velocity
            d.qvel[r.qvel_adr : r.qvel_adr + 6] *= 0.0
        if self.colony is not None:
            self.colony.after_settle()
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

    def _bind_colony(self, phase: int) -> None:
        """Scenario C: body-frame drive hooks on the shared FleetController + mission / props system."""
        fleet = self.fleet
        ColonyFleet.bind_extra(fleet, self.model)
        fleet.sense = lambda m, d, rc: ColonyFleet.sense(fleet, m, d, rc, cast_rangefinder_fan)
        fleet.write_controls = lambda d: ColonyFleet.write_controls(fleet, d)

        def _update(m, d, rc, applied, demo_vw):
            fleet.sense(m, d, rc)
            self.colony.pre_frame(applied)
        fleet.update = _update
        self.colony = ColonySystem(self, phase)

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
        if self.colony is not None:        # Space: pause / resume the colony mission (all rovers hold)
            self.colony.paused = not self.colony.paused
            return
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
        if op.any_active and self.demo_active and self.colony is None:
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
        if self.colony is not None:
            self.colony.post_frame()           # drive-force -> wheel torque -> Maxon I / T, SOC, props
            self.wheel_torque = [float(v) for v in self.colony.wheel_tau]
        else:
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
                self.stp_stream = False
        if self.stp_stream and self.time + 1e-9 >= self._stp_next_t:
            self.publish_stp_frame()

    # --- bridge / toggles ---------------------------------------------------

    def publish_stp_frame(self) -> None:
        """Send one ``STPFramePacket`` and advance the 20-50 Hz stream schedule."""
        try:
            if self._stp_builder is None:
                from visor_modules.mujoco_sim.stp_sync import FramePacketBuilder
                self._stp_builder = FramePacketBuilder(self, getattr(self.bridge, "datum_offset_cm", (0.0, 0.0, 0.0)))
            self.bridge.publish_frame(self._stp_builder.build())
        except Exception as exc:  # pragma: no cover - never let a bridge kill the sim
            print(f"[VISOR] STP frame error ({exc}); falling back to --bridge none")
            try:
                self.bridge.close()
            except Exception:
                pass
            self.bridge = make_bridge("none")
            self.stp_stream = False
            return
        while self._stp_next_t <= self.time + 1e-9:
            self._stp_next_t += self._stp_period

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
            elif kind == "mode":
                self.visor_on = cmd.get("mode") == "VISOR"
            elif kind == "set_latency":
                self.fleet.set_latency(float(cmd.get("latency_s", self.fleet.latency_s)))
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
        if self.colony is not None:
            out.update(self.colony.summary())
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
        if self.colony is not None:
            b["rover_keepout"] = self.colony.min_rover_gap()[0] < KEEPOUT_R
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
        if self.colony is not None:
            self._colony_row(row)
        return row

    def _colony_row(self, row: Dict[str, float]) -> None:
        """Scenario C mapping onto the unchanged 43 SCHEMA columns (see SCHEMA.md section 5)."""
        cs = self.colony
        r = self.selected
        u_v, u_w = r.vw_cmd if r.vw_cmd is not None else (0.0, 0.0)
        v_body = float(row["vx"])
        wheel_w = float(np.mean([self.data.qvel[j] for j in r.wheel_dofs]))
        v_wheel = TC_WHEEL_R * wheel_w
        row.update(u_v_cmd=u_v, u_w_cmd=u_w, track_err_v=u_v - v_body,
                   wheel_slip=(v_wheel - v_body) / max(abs(v_wheel), 0.05))
        pay = cs.payload()
        team = cs.team()
        q = self.data.qpos
        row.update(
            payload_x=pay[0], payload_y=pay[1], payload_z=pay[2],
            cable_length=cs.cable_length(),
            boom_yaw=float(q[cs.arm_q[0]]), boom_pitch=float(q[cs.arm_q[1]]),
            hoist_tension=cs.team_force(),
            hoist_current=max(self.motors[i].current for i in team),
            hoist_temp=max(self.motors[i].temp for i in team),
        )
        if cs.phase >= 5:
            tp = self.data.xpos[cs.truss]
            tyaw = yaw_from_mat(self.data.xmat[cs.truss].reshape(3, 3))
            row.update(hitch_angle=wrap_pi(tyaw - (r.yaw + (math.pi if r.index in (5, 6) else 0.0))),
                       trailer_x=tp[0], trailer_y=tp[1], trailer_yaw=tyaw)

    # --- predictive overlays (computed once per frame) ----------------------

    def horizon_s(self) -> float:
        return self.planner.horizon_s()

    def _vw_schedule(self, rover: RoverState, n: int):
        self.planner.sim = self
        return self.planner._vw_schedule(rover, n)

    def compute_overlays(self) -> None:
        self.overlay = self.planner.compute(self)

    def _boom_tip_plan(self, taus):
        self.planner.sim = self
        return self.planner._boom_tip_plan(taus)

    def _crane_forecast(self, lat: float, horizon: float):
        self.planner.sim = self
        return self.planner._crane_forecast(lat, horizon)

    # --- HUD text ----------------------------------------------------------

    def mode_label(self, r: RoverState) -> str:
        return {"AUTO": "AUTO WANDER", "MANUAL": "MANUAL", "HOLD": "HOLD", "DEMO": "AUTO DEMO"}[r.cmd.mode]

    def status_rows(self) -> List[Tuple[str, str]]:
        sel = self.selected
        k = self.fleet.selected
        lat = self.fleet.latency_s
        delayed = " (cmd delayed)" if self.delay_mode == "SIM" and sel.cmd.mode == "MANUAL" else ""
        who = "Carrier" if self.scenario == "crane" else f"Rover {sel.index + 1}"
        if self.colony is not None:
            who = sel.name
        rows = [
            ("VISOR | Lunar South Pole", f"Scenario {SCENARIO_TITLES[self.scenario]}"),
            ("Selected", f"{who}  {self.mode_label(sel)}{delayed}"),
            ("Speed / Min range", f"{sel.speed:.2f} m/s   {sel.min_range:.2f} m"),
            ("RTT latency / Delay", f"{lat:.2f} s   {self.delay_mode}"),
        ]
        if self.colony is not None:
            rows.extend(self._colony_status())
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
        if self.demo_active and self.colony is None:
            rows.append(("Auto demo", self.demo_phase))
        if self.trial is not None:
            tr_ = self.trial
            rows.append(("Trial", f"TRIAL: REC {tr_.elapsed:.1f}s  B{tr_.boundary.count} L{tr_.limits.count}"))
        else:
            rows.append(("Trial", "idle"))
        if self.recorder is not None:
            rows.append(("Rollout CSV", f"REC {self.recorder.rows} rows @10Hz"))
        return rows


    def _colony_status(self) -> List[Tuple[str, str]]:
        cs = self.colony
        hot = [i for i in range(cs.n) if self.motors[i].temp > 70.0 or cs.soc[i] < TC_BATT_LOW]
        state = "PAUSED" if cs.paused else ("AUTO" if self.demo_active else "SUPERVISED")
        rows = [
            ("Mission phase", f"{cs.phase}/{TC_N_PHASES}  {TC_PHASE_TITLES[cs.phase - 1]}  [{state}]"),
            ("Step", cs.phase_step or "-"),
            ("Active sub-team", cs.target_label()),
            ("Swarm health", f"SOC min {np.min(cs.soc) * 100:.0f}%   Maxon Tmax {max(mm.temp for mm in self.motors):.0f} C"
                             + (f"   ALERT {', '.join(TC_ROVER_NAMES[i] for i in hot)}" if hot else "   all nominal")),
        ]
        if cs.phase <= 2:
            ok = cs.push["total"] >= 0.98 * BREAKAWAY_N
            rows.append(("Force share / need", f"{cs.push['total']:5.0f} N / {BREAKAWAY_N:.0f} N  {'OK' if ok else 'LOW'}"))
            rows.append(("Pad ring clearance", f"{cs.boulder_clear_dist():+.2f} m"))
        elif cs.phase == 3:
            rows.append(("push_1 ORU / drive", f"SOC {cs.soc[1] * 100:.0f}%   {self.motors[1].temp:.0f} C"))
            rows.append(("ORU-A / ORU-B", f"{cs.oru_at['a']}  /  {cs.oru_at['b']}"))
        elif cs.phase == 4:
            rows.append(("Berm fill (lanes)", f"{np.mean(cs.fill) * 100:3.0f}%   " +
                         " ".join(f"{f * 100:3.0f}" for f in cs.fill)))
        elif cs.phase == 5:
            f = cs.formation
            st = ["OK", "CAUTION", "CORRECT"][int(f["status"])]
            rows.append(("Formation drift", f"{f['drift']:+.2f} m (max {f['drift_max']:.2f})  {st}"))
        else:
            rows.append(("Cable laid / plug", f"{cs.cable_length():.1f} m   {cs.plug_at.upper()}"))
            rows.append(("Habitat B power", "ONLINE" if cs.mated else "offline"))
        return rows


# ---------------------------------------------------------------------------
# Space Teams PRO hybrid backend runners (visor.py --export-stp-manifest / --headless-bridge)
# ---------------------------------------------------------------------------

def run_export_stp_manifest(settings: SimSettings, out_dir: Path, scenarios: Sequence[str]) -> int:
    """Build each scenario (no window / texture) and write ``<scenario>_dem.npy`` + ``<scenario>_manifest.json``."""
    import dataclasses

    out_dir = Path(out_dir)
    for name in scenarios:
        sim = VisorSim(dataclasses.replace(settings, scenario=name, bridge="none", bridge_endpoint=None,
                                           stp_cmd_port=None, texture=False))
        dem_path, man_path = export_scene_manifest(sim, out_dir)
        man = json.loads(man_path.read_text(encoding="utf-8"))
        print(f"[STP] {name:8s} dem {man['dem']['rows']}x{man['dem']['cols']} sha256 {man['dem']['sha256'][:12]}...  "
              f"{len(man['static_colliders'])} colliders, {len(man['kinematic_entities'])} entities")
        print(f"[STP]          -> {dem_path}\n[STP]          -> {man_path}")
        sim.close()
    return 0


def run_headless_bridge(settings: SimSettings, steps: int = 0, realtime: bool = True) -> int:
    """
    MuJoCo physics server: no window, step 20 ms control frames, stream ``STPFramePacket``s and poll
    STP reverse commands through the ``--bridge stp`` bridge. ``steps == 0`` runs until Ctrl-C;
    ``realtime`` paces the loop to wall-clock so STP replays at 1.0x.
    """
    sim = VisorSim(settings)
    if not sim.stp_stream:
        print("[STP] --headless-bridge needs a working --bridge stp (bridge unavailable); aborting")
        sim.close()
        return 1
    br = sim.bridge
    mode = "dry-run (no sockets)" if getattr(br, "dry_run", True) else \
        f"UDP -> {br.endpoint[0]}:{br.endpoint[1]}, commands <- :{br.cmd_port}"
    print(f"[STP] headless physics server | scenario={sim.scenario} | {mode} | {1.0 / sim._stp_period:.0f} Hz | "
          f"steps={'unbounded (Ctrl-C)' if steps <= 0 else steps}")
    rc = 0
    try:
        if settings.stp_wait_terrain:
            from visor_modules.mujoco_sim.stp_sync import FramePacketBuilder
            print("[STP] waiting for terrain_ready handshake ...")
            hello = FramePacketBuilder(sim).hello(1.0 / sim._stp_period)
            if br.wait_for_terrain_ready(hello=hello):
                print("[STP] terrain_ready received")
            else:
                print("[STP] terrain_ready not received (timeout / no reverse channel); continuing")
        sim.publish_stp_frame()  # t = 0 pose so STP can place actors before the first step
        t_wall = time.perf_counter()
        n = 0
        while steps <= 0 or n < steps:
            sim.step_frame(OperatorInput())
            n += 1
            if not (np.all(np.isfinite(sim.data.qpos)) and np.all(np.isfinite(sim.data.qvel))):
                print(f"[STP] FAIL non-finite state at frame {n} (t={sim.time:.3f}s)")
                rc = 1
                break
            if realtime:
                lag = t_wall + n * FRAME_DT - time.perf_counter()
                if lag > 0.0:
                    time.sleep(lag)
        wall = time.perf_counter() - t_wall
        print(f"[STP] done: {n} frames, sim_t={sim.time:.2f}s, wall={wall:.2f}s, frames_sent={br.frames_sent}, "
              f"commands_received={br.commands_received}, send_errors={br.send_errors}")
    except KeyboardInterrupt:
        print("\n[STP] interrupted")
    finally:
        sim.close()
    return rc
