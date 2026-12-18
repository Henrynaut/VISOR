"""
Scenario C runtime - Multi-Robot Swarm Lunar Base Construction (``--scenario colony``).

* ``ColonyFleet``  - FleetController for the 7 body-frame velocity-driven colony rovers
  (traction-limited forward / lateral-grip / yaw-rate drives + spinning visual wheels).
* ``ColonySystem`` - props (1.2 t monolith, berm rocks, solar truss, mocap ORUs / cable beads),
  protective-berm heightfield growth, battery + Maxon EC-i 52 thermal state, svc_1 arm IK,
  the 6-phase supervisory mission state machine, and the simulator-agnostic VISOR overlay dict.

Mission (auto-demo, or jump with keys 1-6 / HUD phase buttons):
  P1 scout crater-rim LiDAR survey  ->  P2 4-rover synchronized monolith push  ->
  P3 hot-swap battery ORU at the Charging Hub  ->  P4 4-grader protective Habitat B berm  ->
  P5 tandem solar-truss transport  ->  P6 HV power cable lay + svc_1 plug-in (Habitat B online).
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import mujoco

from visor_modules.config import (
    FRAME_DT, HFIELD_NCOL, HFIELD_NROW, HFIELD_PEAK, RAY_MAX_DIST, TC_BASE, TC_BATT_LOW, TC_BATT_WH,
    TC_BAY_POSE, TC_BERM_ARC_DEG, TC_BERM_H, TC_BERM_R, TC_BERM_SIGMA, TC_BLADE_STOP_R,
    TC_BOULDER_HALF, TC_BOULDER_MASS, TC_BOULDER_MU, TC_CABLE_ROUTE, TC_GRADER_R0, TC_GROUPS,
    TC_HAB_B_C, TC_HUB_TERMINAL, TC_LANES_DEG, TC_LAT_FMAX, TC_N_BEADS, TC_N_PHASES, TC_PAD_C,
    TC_PAD_R, TC_PEDESTAL, TC_PHASE_SHORT, TC_PHASE_TEAMS, TC_PHASE_TITLES, TC_PUSH_FMAX,
    TC_RACK_SLOTS, TC_RIDE_H, TC_RING_R, TC_ROVER_NAMES, TC_ROVER_ROLES, TC_SCOUT_CRATER,
    TC_SCOUT_OVERWATCH, TC_SOCKET_DZ, TC_SPAWNS, TC_SPOIL_C, TC_SPOIL_HALF, TC_SVC_ORU_POSE,
    TC_TRUSS_GOAL, TC_TRUSS_LIFT, TC_TRUSS_PATH, TC_TRUSS_PIN, TC_TRUSS_START, TC_WHEEL_R,
    G_LUNAR, wrap_pi, yaw_from_mat,
)
from visor_modules.dynamics import MaxonECi52
from visor_modules.mujoco_sim.colony_world import (
    ARM_BASE_LOCAL, ARM_L1, ARM_L2, ARM_L3, ARM_REACH, ARM_SH_Z, ARM_STOW, BERM_ROCK_HALF,
    BERM_ROCK_OFFS, COLONY_HALF_TRACK, ORU_BAY_LOCAL, ORU_HALF, ORU_HANDLE_DZ, OUTLET_LOCAL,
    RACK_SHELF_DZ, TRUSS_PIN_H, colony_rock_layout,
)
from visor_modules.mujoco_sim.terrain import habitat_berm_window

ROLE_LABEL = {"scout": "Scout", "pusher": "Dozer", "tug": "Spool/Truss", "svc": "Service arm"}
BREAKAWAY_N = TC_BOULDER_MASS * G_LUNAR * TC_BOULDER_MU        # ~972 N static friction
DEMO_SOC_SCALE = 18.0       # demo-time battery drain multiplier (minutes-long mission)
P_BASE_W = 35.0             # avionics / heater baseline draw per rover
KEEPOUT_R = 0.95            # rounded-pill inter-rover keep-out (center-line clearance)
PLUG_HALF = 0.07
SOCKET_FACE_X = 0.16        # pedestal centre -> socket face (+x)


def _quat_yaw(yaw: float) -> np.ndarray:
    return np.array([math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)])


def _min_jerk(tau: float) -> float:
    tau = min(max(tau, 0.0), 1.0)
    return tau ** 3 * (10.0 - 15.0 * tau + 6.0 * tau ** 2)


def _polyline_offset(pts: Sequence[Tuple[float, float]], p: np.ndarray) -> Tuple[float, float, np.ndarray]:
    """(signed lateral offset [left +], arc-length s, tangent) of ``p`` w.r.t. a polyline."""
    best = (1e9, 0.0, np.array([1.0, 0.0]))
    s_acc = 0.0
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        a, b = np.array([x0, y0]), np.array([x1, y1])
        seg = b - a
        L = float(np.linalg.norm(seg)) + 1e-9
        t = float(np.clip(np.dot(p - a, seg) / (L * L), 0.0, 1.0))
        q = a + t * seg
        d = float(np.linalg.norm(p - q))
        if d < abs(best[0]):
            tan = seg / L
            sign = 1.0 if (tan[0] * (p - q)[1] - tan[1] * (p - q)[0]) >= 0 else -1.0
            best = (sign * d, s_acc + t * L, tan)
        s_acc += L
    return best


def _polyline_length(pts) -> float:
    return float(sum(math.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:])))


# ---------------------------------------------------------------------------
# Rover behaviours (per-rover (v, w) generators)
# ---------------------------------------------------------------------------

class Behavior:
    done = True
    label = "HOLD"

    def command(self, rig: "ColonySystem", i: int) -> Tuple[float, float]:
        return 0.0, 0.0


class Hold(Behavior):
    pass


class Route(Behavior):
    """Waypoint follower: turn-in-place on large heading errors, slow final approach, final yaw."""

    def __init__(self, pts, speed: float = 0.45, final_yaw: Optional[float] = None, reverse: bool = False,
                 tol: float = 0.08, yaw_tol: float = 0.035, label: str = "ROUTE"):
        self.pts = [np.array(p, dtype=float) for p in pts]
        self.speed, self.final_yaw, self.reverse = speed, final_yaw, reverse
        self.tol, self.yaw_tol, self.k = tol, yaw_tol, 0
        self.done = False
        self.label = label

    def command(self, rig, i):
        pos, yaw = rig.xy(i), rig.yaw(i)
        while self.k < len(self.pts):
            last = self.k == len(self.pts) - 1
            d = float(np.linalg.norm(self.pts[self.k] - pos))
            if d < (self.tol if last else 0.40):
                self.k += 1
                continue
            break
        if self.k < len(self.pts):
            tgt = self.pts[self.k]
            dvec = tgt - pos
            d = float(np.linalg.norm(dvec))
            hd = math.atan2(dvec[1], dvec[0]) + (math.pi if self.reverse else 0.0)
            err = wrap_pi(hd - yaw)
            last = self.k == len(self.pts) - 1
            v = min(self.speed, 0.55 * d + 0.05) if last else self.speed
            if abs(err) > 0.45:
                v = 0.0
                w = float(np.clip(1.6 * err, -0.6, 0.6))
            else:
                v *= max(0.0, math.cos(err)) ** 2
                w = float(np.clip(2.0 * err, -0.6, 0.6))
            return (-v if self.reverse else v), w
        if self.final_yaw is not None:
            err = wrap_pi(self.final_yaw - yaw)
            if abs(err) > self.yaw_tol:
                w = float(np.clip(1.5 * err, -0.5, 0.5))
                if abs(w) < 0.06:
                    w = math.copysign(0.06, err)
                return 0.0, w
        self.done = True
        return 0.0, 0.0


class Func(Behavior):
    def __init__(self, fn: Callable[[], Tuple[float, float]], label: str = "TEAM"):
        self.fn, self.done, self.label = fn, False, label

    def command(self, rig, i):
        return self.fn()


# ---------------------------------------------------------------------------
# Fleet controller
# ---------------------------------------------------------------------------

class ColonyFleet:
    """Mixin-style hooks installed on a ``FleetController`` instance for the colony rovers."""

    @staticmethod
    def bind_extra(fleet, model) -> None:
        for r in fleet.rovers:
            p = f"r{r.index}"
            r.name = TC_ROVER_NAMES[r.index]
            r.role = TC_ROVER_ROLES[r.index]
            r.a_fwd = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}_fwd")
            r.a_lat = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}_lat")
            r.a_yaw = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"{p}_yaw")

    @staticmethod
    def sense(fleet, model, data, ray_cache, cast_fn) -> None:
        sel = fleet.selected
        for rover in fleet.rovers:
            rover.pos = data.xpos[rover.body_id].copy()
            rover.mat = data.xmat[rover.body_id].reshape(3, 3).copy()
            rover.yaw = yaw_from_mat(rover.mat)
            if rover.index == sel:          # rangefinder fan for the selected rover only
                origin = data.site_xpos[rover.lidar_site].copy()
                rays = cast_fn(model, data, origin, rover.yaw, rover.body_id)
                ray_cache[rover.index] = rays
                rover.min_range = min((r[2] for r in rays), default=RAY_MAX_DIST)
            else:
                ray_cache[rover.index] = []
                rover.min_range = RAY_MAX_DIST
            vel = data.qvel[rover.qvel_adr: rover.qvel_adr + 3]
            rover.speed = float(math.hypot(vel[0], vel[1]))
            rover.v_body = float(rover.mat[:, 0] @ vel)

    @staticmethod
    def write_controls(fleet, data) -> None:
        for r in fleet.rovers:
            v, w = r.vw_cmd if r.vw_cmd is not None else (0.0, 0.0)
            data.ctrl[r.a_fwd] = v
            data.ctrl[r.a_lat] = r.lat_cmd
            data.ctrl[r.a_yaw] = w
            wl = (v - w * COLONY_HALF_TRACK) / TC_WHEEL_R
            wr = (v + w * COLONY_HALF_TRACK) / TC_WHEEL_R
            r.cmd.left, r.cmd.right = wl, wr
            for aid, side in zip(r.act_ids, r.act_sides):
                data.ctrl[aid] = wl if side == "L" else wr


# ---------------------------------------------------------------------------
# Colony rig + mission
# ---------------------------------------------------------------------------

class ColonySystem:
    """Scenario C props, berm, power / thermal, svc_1 arm, mission state machine and overlays."""

    def __init__(self, sim, phase: int = 1):
        self.sim = sim
        m = sim.model
        self.m, self.d = m, sim.data
        self.n = len(TC_ROVER_NAMES)
        nid = lambda t, n: mujoco.mj_name2id(m, t, n)
        B, J, A, S, G, E = (mujoco.mjtObj.mjOBJ_BODY, mujoco.mjtObj.mjOBJ_JOINT, mujoco.mjtObj.mjOBJ_ACTUATOR,
                            mujoco.mjtObj.mjOBJ_SITE, mujoco.mjtObj.mjOBJ_GEOM, mujoco.mjtObj.mjOBJ_EQUALITY)
        self.rovers = sim.fleet.rovers
        self.boulder = nid(B, "boulder")
        self.boulder_q = int(m.jnt_qposadr[m.body_jntadr[self.boulder]])
        self.boulder_v = int(m.jnt_dofadr[m.body_jntadr[self.boulder]])
        self.rocks = [nid(B, f"bermrock_{k}") for k in range(len(colony_rock_layout()))]
        self.rock_q = [int(m.jnt_qposadr[m.body_jntadr[b]]) for b in self.rocks]
        self.rock_v = [int(m.jnt_dofadr[m.body_jntadr[b]]) for b in self.rocks]
        self.truss = nid(B, "truss")
        self.truss_q = int(m.jnt_qposadr[m.body_jntadr[self.truss]])
        self.truss_v = int(m.jnt_dofadr[m.body_jntadr[self.truss]])
        self.eq_svc, self.eq_tug = nid(E, "truss_cradle_svc"), nid(E, "truss_cradle_tug")
        self.cradle = {5: nid(B, "r5_cradle"), 6: nid(B, "r6_cradle")}
        self.pin_site = {5: nid(S, "r5_pin"), 6: nid(S, "r6_pin")}
        self.truss_pin = {6: nid(S, "truss_pin_w"), 5: nid(S, "truss_pin_e")}
        self.a_lift = {5: nid(A, "r5_lift_act"), 6: nid(A, "r6_lift_act")}
        self.j_lift = {k: int(m.jnt_qposadr[nid(J, f"r{k}_lift")]) for k in (5, 6)}
        self.a_pan, self.a_tilt = nid(A, "r0_pan_act"), nid(A, "r0_tilt_act")
        self.j_pan = int(m.jnt_qposadr[nid(J, "r0_pan")])
        self.j_tilt = int(m.jnt_qposadr[nid(J, "r0_tilt")])
        self.mast_cam = nid(S, "r0_mast_cam")
        self.mast_lidar = nid(S, "r0_mast_lidar")
        self.arm_a = [nid(A, f"r6_arm_{j}_act") for j in ("yaw", "sh", "el", "wr")]
        self.arm_q = [int(m.jnt_qposadr[nid(J, f"r6_arm_{j}")]) for j in ("yaw", "sh", "el", "wr")]
        self.grip = nid(S, "r6_grip")
        self.outlet = nid(S, "r5_outlet")
        self.drum = nid(S, "r5_drum")
        mocap = lambda name: int(m.body_mocapid[nid(B, name)])
        self.mc_oru = {"a": mocap("oru_a"), "b": mocap("oru_b")}
        self.mc_head = mocap("cable_head")
        self.mc_beads = [mocap(f"bead_{k}") for k in range(TC_N_BEADS)]
        self.mc_plug = mocap("cable_plug")
        self.tendon = nid(mujoco.mjtObj.mjOBJ_TENDON, "power_cable")
        g = lambda name: nid(G, name)
        self.g_beacons = [g(f"habB_beacon_{k}") for k in range(3)]
        self.g_socket = g("habB_socket_lamp")
        self.g_charger = g("bay_charger_lamp")
        self.g_rack = [g("rack_lamp_0"), g("rack_lamp_1")]
        self.g_status = [g(f"r{i}_status") for i in range(self.n)]
        self.g_truss_led = [g(f"truss_led_{k}") for k in range(5)]
        self.g_terminal = g("hub_terminal_lamp")
        self.g_oru_lamp = {"a": g("oru_a_lamp"), "b": g("oru_b_lamp")}
        self.svc_lat_range = m.actuator_forcerange[self.rovers[6].a_lat].copy()
        # berm heightfield window (grown lane by lane as graders deliver rocks)
        self.hf_adr = int(m.hfield_adr[0])
        rows, cols, radial, lane_w = habitat_berm_window(
            HFIELD_NROW, HFIELD_NCOL, TC_HAB_B_C, TC_BERM_R, TC_BERM_SIGMA, TC_BERM_ARC_DEG, TC_LANES_DEG)
        self.berm_rows, self.berm_cols = rows, cols
        self.berm_radial, self.berm_lane_w = radial, lane_w
        self.berm_base = sim.world.elevation[rows, cols].copy()
        self.fill = np.zeros(len(TC_LANES_DEG))
        self.fill_target = np.zeros(len(TC_LANES_DEG))
        self.fill_applied = np.zeros(len(TC_LANES_DEG))
        self.hfield_version = 0
        self.lane_of_rock = [k // len(BERM_ROCK_OFFS) for k in range(len(self.rocks))]
        # power / thermal
        self.soc = np.array([0.88, 0.36, 0.84, 0.81, 0.83, 0.86, 0.80])
        self.motors = [MaxonECi52(gear=30.0, eta=0.80) for _ in range(self.n)]
        for k, t0 in enumerate((32.0, 58.0, 34.0, 33.0, 35.0, 31.0, 30.0)):
            self.motors[k].temp = t0
        # push_1 arrives from the previous shift with a dust-fouled drive radiator (derated thermal path)
        self.motors[1].R_TH, self.motors[1].T_AMB = 5.5, 45.0
        self.drive_force = np.zeros(self.n)
        self.wheel_tau = np.zeros(self.n)
        # props state
        self.oru_at = {"a": "bay", "b": "rack1"}      # bay | grip | rack0 | rack1
        self.oru_soc = {"a": float(self.soc[1]), "b": 0.98}
        self.grip_hold: Optional[Tuple[str, float]] = None   # ("oru_a"|"oru_b"|"plug", yaw offset)
        self.plug_at = "spool"                          # spool | grip | socket
        self.laid: List[np.ndarray] = []
        self.cable_active = False
        self.mated = False
        self.truss_latched = False
        self.latch_blend = 1.0
        self.latch_from: Dict[int, np.ndarray] = {}
        self.lift_target = {5: 0.0, 6: 0.0}
        self.disturb_until = -1.0
        self.disturb_force = np.zeros(3)
        self.pan_target, self.tilt_target = 0.0, -0.30
        self.focus = np.array([0.0, 0.0, TC_BASE + 0.5])
        self.lidar_sweep = False
        self.sweep_phase = 0.0
        self.flags: Dict[str, bool] = {"monolith_flagged": False, "pad_clear": False, "oru_swapped": False,
                                       "berm_done": False, "truss_installed": False, "online": False}
        self.arm_queue: List[Tuple[str, object, float]] = []
        self.arm_seg_t0 = 0.0
        self.arm_seg_from: object = None
        self.arm_q_target = np.array(ARM_STOW, dtype=float)
        self.arm_busy = False
        # supervisory selection: group index (0..2) or None for an individual rover
        self.target_group: Optional[int] = 0
        self.phase = int(phase)
        self.phase_step = ""
        self.phase_t0 = 0.0
        self.paused = False
        self.complete = False
        self.beh: List[Behavior] = [Hold() for _ in range(self.n)]
        self.hold_pose: List[Optional[Tuple[np.ndarray, float]]] = [None] * self.n
        self.team_v = 0.0
        self.formation = {"drift": 0.0, "drift_max": 0.0, "status": 0, "s": 0.0, "spacing_err": 0.0}
        self.push = {"active": False, "contact": [False] * 4, "share": [0.0] * 4, "total": 0.0}
        self.events: List[Tuple[float, str]] = []
        self.stage(self.phase)
        self._gen: Optional[Iterator] = None

    # ------------------------------------------------------------------ helpers
    def xy(self, i: int) -> np.ndarray:
        return self.d.xpos[self.rovers[i].body_id][:2].copy()

    def yaw(self, i: int) -> float:
        return yaw_from_mat(self.d.xmat[self.rovers[i].body_id].reshape(3, 3))

    @property
    def t(self) -> float:
        return float(self.d.time)

    def ground(self, x: float, y: float) -> float:
        return self.sim.terrain.height(x, y)

    def log(self, text: str) -> None:
        self.events.append((self.t, text))
        self.events = self.events[-6:]

    def team(self) -> Tuple[int, ...]:
        if self.target_group is not None:
            return TC_GROUPS[self.target_group][1]
        return (self.sim.fleet.selected,)

    def target_label(self) -> str:
        if self.target_group is not None:
            return TC_GROUPS[self.target_group][0]
        i = self.sim.fleet.selected
        return f"{TC_ROVER_NAMES[i]} ({ROLE_LABEL[TC_ROVER_ROLES[i]]})"

    def cycle_target(self) -> None:
        """Tab: Swarm Pushers -> ORU Service -> Truss Team -> scout_1 .. svc_1 -> ..."""
        order = [("g", k) for k in range(len(TC_GROUPS))] + [("r", i) for i in range(self.n)]
        cur = ("g", self.target_group) if self.target_group is not None else ("r", self.sim.fleet.selected)
        kind, val = order[(order.index(cur) + 1) % len(order)]
        self.set_target(kind, val)

    def set_target(self, kind: str, val: int) -> None:
        if kind == "g":
            self.target_group = int(val)
            self.sim.fleet.select(TC_GROUPS[val][1][0])
        else:
            self.target_group = None
            self.sim.fleet.select(int(val))

    # ------------------------------------------------------------------ staging
    def _place(self, i: int, x: float, y: float, yaw: float) -> None:
        q = self.rovers[i].qpos_adr
        self.d.qpos[q:q + 3] = (x, y, self.sim.terrain.max_height(x, y, 0.45, 0.3) + TC_RIDE_H + 0.004)
        self.d.qpos[q + 3:q + 7] = _quat_yaw(yaw)
        self.d.qvel[self.rovers[i].qvel_adr:self.rovers[i].qvel_adr + 6] = 0.0

    def _place_free(self, qadr: int, x: float, y: float, z: float, yaw: float) -> None:
        self.d.qpos[qadr:qadr + 3] = (x, y, z)
        self.d.qpos[qadr + 3:qadr + 7] = _quat_yaw(yaw)

    def rock_seat(self, k: int) -> Tuple[float, float, float]:
        lane = self.lane_of_rock[k]
        th = math.radians(TC_LANES_DEG[lane])
        dr, dt = BERM_ROCK_OFFS[k % len(BERM_ROCK_OFFS)]
        r = TC_BLADE_STOP_R - 0.20 - (0.0 if dr > 0 else 0.34)
        hx, hy = TC_HAB_B_C
        x = hx + r * math.cos(th) - math.sin(th) * dt
        y = hy + r * math.sin(th) + math.cos(th) * dt
        return x, y, th

    def stage(self, phase: int) -> None:
        """Canonical start-of-phase state (keys 1-6 / phase buttons rebuild the sim at phase k)."""
        d = self.d
        for k, (x, y, yaw) in enumerate(TC_SPAWNS):
            self._place(k, x, y, yaw)
        for k, qa in enumerate(self.arm_q):
            d.qpos[qa] = ARM_STOW[k]
        if phase >= 2:
            self._place(0, *TC_SCOUT_OVERWATCH)
            self.flags["monolith_flagged"] = True
        if phase >= 3:
            self._place_free(self.boulder_q, 8.2, 0.0, self.ground(8.2, 0.0) + 0.003, 0.0)
            for i, (x, y) in zip((2, 1, 3, 4), ((5.5, 1.125), (4.1, 0.375), (5.5, -0.375), (4.1, -1.125))):
                self._place(i, x, y, 0.0)
            self.flags["pad_clear"] = True
            self.soc[1], self.motors[1].temp = 0.19, 74.0
            for i in (2, 3, 4):
                self.soc[i] -= 0.10
                self.motors[i].temp = 52.0
        if phase >= 4:
            self._place(1, *TC_BAY_POSE)
            self._place(6, *TC_SVC_ORU_POSE)
            self.oru_at = {"a": "rack0", "b": "bay"}
            self.oru_soc = {"a": 0.19, "b": 0.98}
            self.soc[1], self.motors[1].temp = 0.98, 55.0
            self.flags["oru_swapped"] = True
        if phase >= 5:
            for k, qa in enumerate(self.rock_q):
                x, y, th = self.rock_seat(k)
                self._place_free(qa, x, y, 0.0, th)
            self.fill[:] = self.fill_target[:] = 1.0
            self._apply_berm(force=True)
            for k, qa in enumerate(self.rock_q):
                x, y, th = self.rock_seat(k)
                d.qpos[qa + 2] = self.sim.terrain.max_height(x, y, 0.15, 0.15) + BERM_ROCK_HALF[2] + 0.01
            for i, lane in zip((1, 4, 3, 2), TC_LANES_DEG):
                th = math.radians(lane)
                hx, hy = TC_HAB_B_C
                self._place(i, hx + 7.6 * math.cos(th), hy + 7.6 * math.sin(th), th + math.pi)
            self._place(6, 5.0, -9.0, math.pi)
            self.flags["berm_done"] = True
        if phase >= 6:
            gx, gy = TC_TRUSS_GOAL
            tyaw = -0.096
            self._place_free(self.truss_q, gx, gy, self.ground(gx, gy) + TRUSS_PIN_H + 0.002, tyaw)
            c, s = math.cos(tyaw), math.sin(tyaw)
            self._place(6, gx - 3.5 * c, gy - 3.5 * s, tyaw + math.pi)
            self._place(5, gx + 3.5 * c, gy + 3.5 * s, tyaw + math.pi)
            self.flags["truss_installed"] = True
        self._update_mocap()

    def hold_ctrl(self, d) -> None:
        """Position-servo targets that must survive the zero-ctrl settle pre-roll."""
        for k, a in enumerate(self.arm_a):
            d.ctrl[a] = self.arm_q_target[k]
        d.ctrl[self.a_pan], d.ctrl[self.a_tilt] = self.pan_target, self.tilt_target
        for k in (5, 6):
            d.ctrl[self.a_lift[k]] = self.lift_target[k]

    def after_settle(self) -> None:
        for b in [self.boulder_v, self.truss_v] + self.rock_v:
            self.d.qvel[b:b + 6] = 0.0

    # ------------------------------------------------------------------ berm
    def _apply_berm(self, force: bool = False) -> None:
        if not force and np.max(np.abs(self.fill - self.fill_applied)) < 0.02:
            return
        self.fill_applied = self.fill.copy()
        lane_sum = np.clip(np.tensordot(self.fill, self.berm_lane_w, axes=1), 0.0, 1.0)
        add = (TC_BERM_H / HFIELD_PEAK) * self.berm_radial * lane_sum
        win = self.berm_base + add
        elev = self.sim.world.elevation
        elev[self.berm_rows, self.berm_cols] = win
        self.sim.terrain.e[self.berm_rows, self.berm_cols] = win
        hf = self.m.hfield_data[self.hf_adr: self.hf_adr + HFIELD_NROW * HFIELD_NCOL].reshape(HFIELD_NROW, HFIELD_NCOL)
        hf[self.berm_rows, self.berm_cols] = win
        self.hfield_version += 1

    def rock_lane_progress(self) -> np.ndarray:
        """Fraction of each lane's regolith chunks delivered to the berm toe."""
        hx, hy = TC_HAB_B_C
        out = np.zeros(len(TC_LANES_DEG))
        for k, b in enumerate(self.rocks):
            p = self.d.xpos[b]
            r = math.hypot(p[0] - hx, p[1] - hy)
            prog = float(np.clip((TC_ROCK_R0_EFF - r) / (TC_ROCK_R0_EFF - (TC_BLADE_STOP_R - 0.25)), 0.0, 1.0))
            out[self.lane_of_rock[k]] += prog / len(BERM_ROCK_OFFS)
        return out

    # ------------------------------------------------------------------ arm
    def arm_ik(self, target: np.ndarray) -> np.ndarray:
        """Analytic 4-DOF IK (yaw + planar 3R, gripper vertical) for svc_1 in its chassis frame."""
        bid = self.rovers[6].body_id
        R = self.d.xmat[bid].reshape(3, 3)
        base = self.d.xpos[bid] + R @ np.array(ARM_BASE_LOCAL)
        loc = R.T @ (np.asarray(target) - base)
        yaw = math.atan2(loc[1], loc[0])
        r = math.hypot(loc[0], loc[1])
        zw = loc[2] - ARM_SH_Z + ARM_L3
        dist = math.hypot(r, zw)
        if dist > ARM_L1 + ARM_L2 - 0.02:
            k = (ARM_L1 + ARM_L2 - 0.02) / dist
            r, zw = r * k, zw * k
        D = (r * r + zw * zw - ARM_L1 ** 2 - ARM_L2 ** 2) / (2 * ARM_L1 * ARM_L2)
        el = -math.acos(float(np.clip(D, -1.0, 1.0)))
        sh = math.atan2(zw, r) - math.atan2(ARM_L2 * math.sin(el), ARM_L1 + ARM_L2 * math.cos(el))
        wr = -0.5 * math.pi - sh - el
        return np.array([yaw, sh, el, wr])

    def arm_reach_ok(self, target: np.ndarray) -> bool:
        bid = self.rovers[6].body_id
        R = self.d.xmat[bid].reshape(3, 3)
        base = self.d.xpos[bid] + R @ np.array(ARM_BASE_LOCAL)
        loc = R.T @ (np.asarray(target) - base)
        return math.hypot(math.hypot(loc[0], loc[1]), loc[2] - ARM_SH_Z + ARM_L3) < ARM_REACH

    def arm_go(self, kind: str, goal, T: float) -> None:
        self.arm_queue.append((kind, goal, T))

    def _arm_update(self) -> None:
        t = self.t
        if not self.arm_queue:
            self.arm_busy = False
            return
        self.arm_busy = True
        kind, goal, T = self.arm_queue[0]
        if self.arm_seg_from is None:
            self.arm_seg_t0 = t
            if kind == "joint":
                self.arm_seg_from = self.arm_q_target.copy()
            elif kind == "cart":
                self.arm_seg_from = self.d.site_xpos[self.grip].copy()
            else:
                self.arm_seg_from = 0.0
        s = _min_jerk((t - self.arm_seg_t0) / max(T, 1e-3))
        if kind == "joint":
            q_goal = np.asarray(goal, dtype=float)
            self.arm_q_target = self.arm_seg_from + s * (q_goal - self.arm_seg_from)
        elif kind == "jcart":   # joint-space move to the IK solution of a Cartesian goal
            q_goal = self.arm_ik(np.asarray(goal))
            if not isinstance(self.arm_seg_from, np.ndarray):
                self.arm_seg_from = self.arm_q_target.copy()
            self.arm_q_target = self.arm_seg_from + s * (q_goal - self.arm_seg_from)
        elif kind == "cart":
            p = self.arm_seg_from + s * (np.asarray(goal) - self.arm_seg_from)
            self.arm_q_target = self.arm_ik(p)
        elif kind == "call":
            goal()
            s = 1.0
        if s >= 1.0:
            self.arm_queue.pop(0)
            self.arm_seg_from = None

    def _grab(self, what: str) -> None:
        gyaw = self.yaw(6) + float(self.d.qpos[self.arm_q[0]])
        if what in ("oru_a", "oru_b"):
            key = what[-1]
            self.oru_at[key] = "grip"
            q = self.d.mocap_quat[self.mc_oru[key]]
            oyaw = 2.0 * math.atan2(q[3], q[0])
            self.grip_hold = (what, wrap_pi(oyaw - gyaw))
        else:
            self.plug_at = "grip"
            self.grip_hold = ("plug", 0.0)

    def _release(self, where: str) -> None:
        if self.grip_hold is None:
            return
        what = self.grip_hold[0]
        if what in ("oru_a", "oru_b"):
            self.oru_at[what[-1]] = where
            if where == "bay":                   # the rover now runs on the inserted module
                self.soc[1] = self.oru_soc[what[-1]]
        else:
            self.plug_at = where
        self.grip_hold = None

    # ------------------------------------------------------------------ kinematic props
    def _bay_pose(self, i: int = 1) -> Tuple[np.ndarray, float]:
        bid = self.rovers[i].body_id
        R = self.d.xmat[bid].reshape(3, 3)
        return self.d.xpos[bid] + R @ np.array(ORU_BAY_LOCAL), self.yaw(i)

    def _rack_pose(self, slot: int) -> np.ndarray:
        x, y = TC_RACK_SLOTS[slot]
        return np.array([x, y, TC_BASE + RACK_SHELF_DZ + ORU_HALF[2] + 0.006])

    def socket_point(self) -> np.ndarray:
        qx, qy = TC_PEDESTAL
        return np.array([qx + SOCKET_FACE_X + PLUG_HALF - 0.03, qy, TC_BASE + TC_SOCKET_DZ])

    def _update_mocap(self) -> None:
        d = self.d
        gpos = d.site_xpos[self.grip]
        gyaw = self.yaw(6) + float(d.qpos[self.arm_q[0]])
        for key in ("a", "b"):
            mc = self.mc_oru[key]
            at = self.oru_at[key]
            if at == "bay":
                p, yaw = self._bay_pose(1)
            elif at == "grip":
                p = gpos - np.array([0.0, 0.0, ORU_HANDLE_DZ])
                yaw = gyaw + (self.grip_hold[1] if self.grip_hold else 0.0)
            else:
                p, yaw = self._rack_pose(0 if at == "rack0" else 1), 0.5 * math.pi
            d.mocap_pos[mc] = p
            d.mocap_quat[mc] = _quat_yaw(yaw)
        # power cable: head at the hub terminal, laid beads on the regolith, rest on the tug_1 spool
        tx, ty = TC_HUB_TERMINAL
        d.mocap_pos[self.mc_head] = (tx, ty - 0.05, TC_BASE + 0.30)
        outlet = d.site_xpos[self.outlet].copy()
        drum = d.site_xpos[self.drum].copy()
        spool = outlet if self.cable_active or self.laid else drum
        for k, mc in enumerate(self.mc_beads):
            d.mocap_pos[mc] = self.laid[k] if k < len(self.laid) else spool
        if self.plug_at == "spool":
            d.mocap_pos[self.mc_plug] = drum + np.array([0.0, 0.0, 0.20])
            d.mocap_quat[self.mc_plug] = _quat_yaw(self.yaw(5) + 0.5 * math.pi)
            if self.cable_active or self.laid:
                d.mocap_pos[self.mc_plug] = outlet + np.array([0.0, 0.0, 0.03])
                d.mocap_quat[self.mc_plug] = _quat_yaw(self.yaw(5))
        elif self.plug_at == "grip":
            d.mocap_pos[self.mc_plug] = gpos - np.array([0.0, 0.0, 0.06])
            d.mocap_quat[self.mc_plug] = _quat_yaw(math.pi)
        else:
            d.mocap_pos[self.mc_plug] = self.socket_point()
            d.mocap_quat[self.mc_plug] = _quat_yaw(math.pi)

    def _lay_cable(self) -> None:
        if not self.cable_active or len(self.laid) >= TC_N_BEADS - 1:
            return
        o = self.d.site_xpos[self.outlet]
        last = self.laid[-1] if self.laid else np.array([TC_HUB_TERMINAL[0], TC_HUB_TERMINAL[1] + 0.25, 0.0])
        if math.hypot(o[0] - last[0], o[1] - last[1]) >= 0.55:
            self.laid.append(np.array([o[0], o[1], self.ground(o[0], o[1]) + 0.03]))

    def _set_rgba(self, gid: int, rgba) -> None:
        if gid >= 0:
            self.m.geom_rgba[gid] = rgba

    def _update_lamps(self) -> None:
        on_g, amber, off, red = (0.15, 0.95, 0.35, 1), (0.95, 0.60, 0.10, 1), (0.30, 0.22, 0.06, 1), (0.95, 0.18, 0.12, 1)
        blink = (int(self.t * 2.0) % 2) == 0
        for g_ in self.g_beacons:
            self._set_rgba(g_, on_g if self.mated else (amber if blink else off))
        self._set_rgba(self.g_socket, on_g if self.mated else (amber if self.plug_at == "grip" else off))
        self._set_rgba(self.g_terminal, on_g if self.cable_active or self.laid else amber)
        for g_ in self.g_truss_led:
            self._set_rgba(g_, on_g if self.mated else off)
        charging = self.phase == 3 and self.oru_at["b"] == "rack1"
        self._set_rgba(self.g_charger, (0.2, 0.6, 1.0, 1) if charging else off)
        self._set_rgba(self.g_rack[0], amber if self.oru_at["a"] == "rack0" else off)
        self._set_rgba(self.g_rack[1], on_g if self.oru_at["b"] == "rack1" else off)
        self._set_rgba(self.g_oru_lamp["a"], red if self.oru_soc["a"] < TC_BATT_LOW else amber)
        self._set_rgba(self.g_oru_lamp["b"], on_g)
        for i, g_ in enumerate(self.g_status):
            hot = self.motors[i].temp > 70.0 or self.soc[i] < TC_BATT_LOW
            sel = i in self.team()
            col = red if (hot and blink) else ((0.2, 0.75, 1.0, 1) if sel else (0.15, 0.85, 0.35, 1))
            self._set_rgba(g_, col)

    # ------------------------------------------------------------------ frame hooks
    def pre_frame(self, applied) -> None:
        """Mission step -> per-rover (v, w) -> ctrl (called after fleet sensing, before physics)."""
        if not self.paused and self.sim.demo_active and not self.complete:
            if self._gen is None:
                self._gen = self._phase_gen(self.phase)
                self.phase_t0 = self.t
            try:
                next(self._gen)
            except StopIteration:
                self._gen = None
                if self.phase < TC_N_PHASES:
                    self.phase += 1
                else:
                    self.complete = True
                    self.phase_step = "Mission complete - Habitat B online"
        team = self.team()
        for i, r in enumerate(self.rovers):
            if self.paused or not self.sim.demo_active:
                v, w = 0.0, 0.0
            else:
                v, w = self.beh[i].command(self, i)
            if applied.drive_active and i in team:      # supervisory nudge of the selected rover / group
                v, w = v + applied.v, w + applied.w
                r.cmd.mode = "MANUAL"
            else:
                r.cmd.mode = "DEMO" if (self.sim.demo_active and not self.paused) else "HOLD"
            lat = 0.0
            if abs(v) < 1e-9 and abs(w) < 1e-9:
                # zero command -> pose hold (a pure velocity servo would creep ~F/kv on slopes)
                if self.hold_pose[i] is None:
                    self.hold_pose[i] = (self.xy(i), self.yaw(i))
                hxy, hyaw = self.hold_pose[i]
                c, s_ = math.cos(self.yaw(i)), math.sin(self.yaw(i))
                e = hxy - self.xy(i)
                v = float(np.clip(1.5 * (c * e[0] + s_ * e[1]), -0.08, 0.08))
                lat = float(np.clip(1.5 * (-s_ * e[0] + c * e[1]), -0.08, 0.08))
                w = float(np.clip(1.5 * wrap_pi(hyaw - self.yaw(i)), -0.1, 0.1))
            else:
                self.hold_pose[i] = None
            r.vw_cmd = (float(np.clip(v, -1.2, 1.2)), float(np.clip(w, -1.0, 1.0)))
            r.lat_cmd = lat
        self._arm_update()
        self._scout_head()
        d = self.d
        for k, a in enumerate(self.arm_a):
            d.ctrl[a] = self.arm_q_target[k]
        d.ctrl[self.a_pan], d.ctrl[self.a_tilt] = self.pan_target, self.tilt_target
        for k in (5, 6):
            cur = float(d.ctrl[self.a_lift[k]])
            d.ctrl[self.a_lift[k]] = cur + float(np.clip(self.lift_target[k] - cur, -0.10 * FRAME_DT, 0.10 * FRAME_DT))
        self._latch_update()
        sb = self.rovers[6].body_id
        if self.t < self.disturb_until:
            d.xfrc_applied[sb, :3] = self.disturb_force
            self.m.actuator_forcerange[self.rovers[6].a_lat] = (-60.0, 60.0)
        else:
            d.xfrc_applied[sb, :3] = 0.0
            self.m.actuator_forcerange[self.rovers[6].a_lat] = self.svc_lat_range

    def post_frame(self) -> None:
        d = self.d
        for i, r in enumerate(self.rovers):
            F = abs(float(d.actuator_force[r.a_fwd]))
            Tq = abs(float(d.actuator_force[r.a_yaw]))
            self.drive_force[i] = float(d.actuator_force[r.a_fwd])
            tau = TC_WHEEL_R * (F / 6.0 + Tq / (6.0 * COLONY_HALF_TRACK))
            self.wheel_tau[i] = tau
            self.motors[i].step(tau, FRAME_DT)
            mech = abs(float(d.actuator_force[r.a_fwd]) * r.v_body) / 0.8
            elec = 6.0 * self.motors[i].current ** 2 * MaxonECi52.R_TERM
            self.soc[i] -= DEMO_SOC_SCALE * (P_BASE_W + mech + elec) * FRAME_DT / (TC_BATT_WH * 3600.0)
            self.soc[i] = float(np.clip(self.soc[i], 0.02, 1.0))
        if self.oru_at["a"] == "bay":
            self.oru_soc["a"] = float(self.soc[1])
        elif self.oru_at["b"] == "bay":
            self.oru_soc["b"] = float(self.soc[1])
        if self.oru_at["a"] in ("rack0", "rack1"):
            self.oru_soc["a"] = min(1.0, self.oru_soc["a"] + 0.004 * FRAME_DT)
        # berm growth follows delivered rocks (rate-limited so collision never jumps)
        prog = self.rock_lane_progress()
        if self.phase == 4 or self.flags["berm_done"]:
            self.fill_target = np.maximum(self.fill_target, prog) if not self.flags["berm_done"] else np.ones_like(prog)
        self.fill += np.clip(self.fill_target - self.fill, 0.0, 0.10 * FRAME_DT)
        self._apply_berm()
        self._lay_cable()
        self._update_mocap()
        self._update_lamps()
        self._measure_push()
        self._measure_formation()
        # Seated berm rocks are decorative once the lanes are full; freeze free-joint
        # DOFs so they cannot tumble down the crest and spike startup |qvel|.
        if self.flags["berm_done"]:
            for vadr in self.rock_v:
                self.d.qvel[vadr:vadr + 6] = 0.0

    def _docked(self) -> bool:
        p = self.xy(1)
        return math.hypot(p[0] - TC_BAY_POSE[0], p[1] - TC_BAY_POSE[1]) < 0.25

    def _scout_head(self) -> None:
        """Mast pan / tilt: LiDAR sweep in P1, otherwise track the phase focus point."""
        d = self.d
        if self.lidar_sweep:
            self.sweep_phase += FRAME_DT
            self.pan_target = 0.95 * math.sin(2 * math.pi * self.sweep_phase / 6.0)
            self.tilt_target = -0.28
            return
        bid = self.rovers[0].body_id
        R = d.xmat[bid].reshape(3, 3)
        head = d.site_xpos[self.mast_cam]
        loc = R.T @ (self.focus - head)
        pan = math.atan2(loc[1], loc[0])
        tilt = math.atan2(loc[2], math.hypot(loc[0], loc[1]))
        self.pan_target += float(np.clip(wrap_pi(pan - self.pan_target), -0.6 * FRAME_DT, 0.6 * FRAME_DT))
        self.tilt_target += float(np.clip(np.clip(tilt, -1.2, 0.6) - self.tilt_target, -0.4 * FRAME_DT, 0.4 * FRAME_DT))

    # ------------------------------------------------------------------ truss latch
    def latch_truss(self) -> None:
        """Activate both cradle pins with zero initial violation, then blend anchors onto the pins."""
        d, m = self.d, self.m
        for k, eq in ((6, self.eq_svc), (5, self.eq_tug)):
            cb = self.cradle[k]
            R = d.xmat[cb].reshape(3, 3)
            pin_w = d.site_xpos[self.truss_pin[k]]
            self.latch_from[k] = R.T @ (pin_w - d.xpos[cb])
            m.eq_data[eq, 3:6] = self.latch_from[k]
            d.eq_active[eq] = 1
        self.truss_latched = True
        self.latch_blend = 0.0

    def release_truss(self) -> None:
        for eq in (self.eq_svc, self.eq_tug):
            self.d.eq_active[eq] = 0
        self.truss_latched = False

    def _latch_update(self) -> None:
        if not self.truss_latched or self.latch_blend >= 1.0:
            return
        self.latch_blend = min(1.0, self.latch_blend + FRAME_DT / 1.5)
        s = _min_jerk(self.latch_blend)
        pin_local = np.array([0.0, 0.0, 0.90])
        for k, eq in ((6, self.eq_svc), (5, self.eq_tug)):
            self.m.eq_data[eq, 3:6] = (1 - s) * self.latch_from[k] + s * pin_local

    # ------------------------------------------------------------------ measurements
    def _measure_push(self) -> None:
        share = [0.0] * 4
        contact = [False] * 4
        for j, i in enumerate((1, 2, 3, 4)):
            share[j] = max(0.0, float(self.drive_force[i])) / TC_PUSH_FMAX
        bp = self.d.xpos[self.boulder]
        for j, i in enumerate((1, 2, 3, 4)):
            p = self.xy(i)
            contact[j] = (abs(p[1] - bp[1]) < TC_BOULDER_HALF[1] + 0.3 and
                          -0.2 < (bp[0] - TC_BOULDER_HALF[0]) - (p[0] + 0.67) < 0.12)
        self.push["share"], self.push["contact"] = share, contact
        self.push["total"] = sum(max(0.0, float(self.drive_force[i])) for j, i in enumerate((1, 2, 3, 4)) if contact[j])

    def _measure_formation(self) -> None:
        tp = self.d.xpos[self.truss][:2]
        off, s, tan = _polyline_offset(TC_TRUSS_PATH, tp)
        self.formation["drift"] = off
        self.formation["s"] = s
        if self.truss_latched:
            self.formation["drift_max"] = max(self.formation["drift_max"], abs(off))
        a = abs(off)
        self.formation["status"] = 0 if a < 0.18 else (1 if a < 0.35 else 2)

    def boulder_clear_dist(self) -> float:
        """Boulder footprint clearance beyond the Habitat B pad ring (negative = still on the pad)."""
        bp = self.d.xpos[self.boulder]
        r = math.hypot(bp[0] - TC_PAD_C[0], bp[1] - TC_PAD_C[1])
        return r - math.hypot(TC_BOULDER_HALF[0], TC_BOULDER_HALF[1]) - TC_RING_R

    def min_rover_gap(self) -> Tuple[float, Tuple[int, int]]:
        best, pair = 99.0, (0, 0)
        for i in range(self.n):
            for j in range(i + 1, self.n):
                dd = float(np.linalg.norm(self.xy(i) - self.xy(j)))
                if dd < best:
                    best, pair = dd, (i, j)
        return best, pair

    # ------------------------------------------------------------------ mission
    def _wait(self, cond: Callable[[], bool], timeout: float = 60.0) -> Iterator[None]:
        t0 = self.t
        while not cond() and self.t - t0 < timeout:
            yield

    def _sleep(self, dt: float) -> Iterator[None]:
        t0 = self.t
        while self.t - t0 < dt:
            yield

    def _all_done(self, idx: Sequence[int]) -> bool:
        return all(self.beh[i].done for i in idx)

    def _step(self, text: str) -> None:
        self.phase_step = text
        self.log(f"P{self.phase} {text}")

    def _phase_gen(self, k: int) -> Iterator[None]:
        for i in range(self.n):
            self.beh[i] = Hold()
        return {1: self._p1, 2: self._p2, 3: self._p3, 4: self._p4, 5: self._p5, 6: self._p6}[k]()

    def _p1(self) -> Iterator[None]:
        self.set_target("r", 0)
        self.focus = np.array([TC_SCOUT_OVERWATCH[0], TC_SCOUT_OVERWATCH[1], TC_BASE + 1.0])
        self._step("scout_1 climbing to crater-rim overwatch")
        x, y, yaw = TC_SCOUT_OVERWATCH
        self.beh[0] = Route([(6.1, 5.9), (x, y)], speed=0.50, final_yaw=yaw, label="OVERWATCH")
        self.focus = np.array([0.0, 0.0, TC_BASE + 0.8])
        yield from self._wait(lambda: self.beh[0].done, 40.0)
        self._step("LiDAR hazard sweep of Construction Sector B")
        self.lidar_sweep, self.sweep_phase = True, 0.0
        yield from self._sleep(6.0)
        self.lidar_sweep = False
        self.flags["monolith_flagged"] = True
        self._step("Monolith flagged (3x rover) on Habitat B pad")
        self.focus = np.array([0.0, 0.0, TC_BASE + 0.9])
        yield from self._sleep(4.0)

    def _p2(self) -> Iterator[None]:
        self.set_target("g", 0)
        self.focus = np.array([0.0, 0.0, TC_BASE + 0.9])
        bx = lambda: float(self.d.xpos[self.boulder][0])
        face = lambda: bx() - TC_BOULDER_HALF[0] - 0.67
        lanes = {1: 0.375, 2: 1.125, 3: -0.375, 4: -1.125}
        self._step("push_1 solo attempt (420 N < 972 N breakaway)")
        self.beh[1] = Func(lambda: (0.30, 2.0 * wrap_pi(0.0 - self.yaw(1))), label="SOLO PUSH")
        yield from self._wait(lambda: self.push["contact"][0] and abs(self.drive_force[1]) > 0.95 * TC_PUSH_FMAX, 20.0)
        x_stall = bx()
        yield from self._sleep(4.0)
        self.log(f"push_1 stalled: boulder moved {abs(bx() - x_stall) * 100:.0f} cm")
        self._step("Swarm wedge forming: push_2..push_4 join")
        self.beh[1] = Func(lambda: (0.08, 2.0 * wrap_pi(0.0 - self.yaw(1))), label="HOLD CONTACT")
        for i in (2, 3, 4):
            self.beh[i] = Route([(face() - 0.25, lanes[i])], speed=0.35, final_yaw=0.0, label="JOIN WEDGE")
        yield from self._wait(lambda: self._all_done((2, 3, 4)), 25.0)
        self._step("4-rover synchronized push to the spoil zone")
        self.push["active"] = True
        goal_x = TC_SPOIL_C[0] - 0.4

        def wedge(i: int) -> Callable[[], Tuple[float, float]]:
            def fn():
                bp = self.d.xpos[self.boulder]
                lane_y = float(bp[1]) + lanes[i]
                p = self.xy(i)
                lead = (p[0] + 0.67) - (bp[0] - TC_BOULDER_HALF[0])      # >0: blade ahead (in contact)
                v = 0.32 + 0.6 * float(np.clip(-lead, -0.1, 0.3))
                if bx() >= goal_x:
                    v = 0.0
                yaw_des = math.atan2(lane_y - p[1], 3.0)
                return v, 2.2 * wrap_pi(yaw_des - self.yaw(i))
            return fn

        for i in (1, 2, 3, 4):
            self.beh[i] = Func(wedge(i), label="SWARM PUSH")
        self.team_v = 0.32
        yield from self._wait(lambda: bx() >= goal_x, 60.0)
        self.push["active"] = False
        self.team_v = 0.0
        self.flags["pad_clear"] = self.boulder_clear_dist() > 0.0
        self._step("Pad cleared - collective force-share OK" if self.flags["pad_clear"] else "Boulder at spoil edge")
        for i, back in ((1, 2.2), (2, 0.8), (3, 0.8), (4, 2.2)):
            p = self.xy(i)
            self.beh[i] = Route([(p[0] - back, p[1])], speed=0.30, reverse=True, final_yaw=0.0, label="BACK OFF")
        yield from self._wait(lambda: self._all_done((1, 2, 3, 4)), 20.0)
        yield from self._sleep(2.0)

    def _p3(self) -> Iterator[None]:
        self.set_target("g", 1)
        self._step("push_1 low SOC / hot drive -> Charging Hub")
        self.log(f"push_1 SOC {self.soc[1] * 100:.0f}%  T {self.motors[1].temp:.0f} C")
        p1 = self.xy(1)
        bx, by, byaw = TC_BAY_POSE
        self.beh[1] = Route([(2.8, p1[1]), (3.0, -3.0), (3.9, -6.0), (3.9, by), (bx, by)], speed=0.50,
                            final_yaw=byaw, label="TO CHARGER")
        sx, sy, syaw = TC_SVC_ORU_POSE
        self.beh[6] = Route([(3.3, -9.8), (3.0, -13.4), (sx, -13.4), (sx, sy)], speed=0.45, final_yaw=syaw,
                            label="TO SERVICE")
        self.focus = np.array([bx, by, TC_BASE + 0.5])
        yield from self._wait(lambda: self._all_done((1, 6)), 90.0)
        self._step("Docked - svc_1 hot-swaps battery ORU")
        yield from self._sleep(1.0)
        up = np.array([0.0, 0.0, 0.22])
        oru_a, _ = self._bay_pose(1)
        h_a = oru_a + np.array([0.0, 0.0, ORU_HANDLE_DZ])
        rack0 = self._rack_pose(0) + np.array([0.0, 0.0, ORU_HANDLE_DZ])
        rack1 = self._rack_pose(1) + np.array([0.0, 0.0, ORU_HANDLE_DZ])
        self.arm_go("jcart", h_a + up, 3.0)
        self.arm_go("cart", h_a, 2.0)
        self.arm_go("call", lambda: self._grab("oru_a"), 0.0)
        self.arm_go("cart", h_a + up, 1.8)
        self.arm_go("jcart", rack0 + up, 3.0)
        self.arm_go("cart", rack0, 1.8)
        self.arm_go("call", lambda: self._release("rack0"), 0.0)
        self.arm_go("cart", rack0 + up, 1.4)
        self.arm_go("jcart", rack1 + up, 2.0)
        self.arm_go("cart", rack1, 1.6)
        self.arm_go("call", lambda: self._grab("oru_b"), 0.0)
        self.arm_go("cart", rack1 + up, 1.8)
        self.arm_go("jcart", h_a + up, 3.0)
        self.arm_go("cart", h_a, 2.4)
        self.arm_go("call", lambda: self._release("bay"), 0.0)
        self.arm_go("cart", h_a + up, 1.4)
        self.arm_go("joint", np.array(ARM_STOW), 3.0)
        yield from self._wait(lambda: self.oru_at["a"] == "grip", 30.0)
        self._step("Depleted ORU-A out -> charging rack")
        yield from self._wait(lambda: self.oru_at["b"] == "grip", 30.0)
        self._step("Fresh ORU-B in - green insertion corridor")
        yield from self._wait(lambda: self.oru_at["b"] == "bay", 30.0)
        self.soc[1] = self.oru_soc["b"]
        self.flags["oru_swapped"] = True
        self._step(f"ORU swap complete - push_1 SOC {self.soc[1] * 100:.0f}%")
        yield from self._wait(lambda: not self.arm_busy, 20.0)
        yield from self._sleep(1.5)

    def _p4(self) -> Iterator[None]:
        self.set_target("g", 0)
        hx, hy = TC_HAB_B_C
        self.focus = np.array([hx + 3.0, hy + 3.0, TC_BASE + 0.5])
        self._step("Graders deploy to radial berm lanes")
        assign = {1: 0, 4: 1, 3: 2, 2: 3}                 # rover -> lane index
        arc = lambda a, r=10.4: (hx + r * math.cos(math.radians(a)), hy + r * math.sin(math.radians(a)))
        p1 = self.xy(1)
        lane24 = TC_LANES_DEG[0]
        self.beh[1] = Route([(p1[0] + 2.0, p1[1])], speed=0.35, reverse=True, label="UNDOCK")
        for delay, i in ((0.0, 2), (4.0, 3), (8.0, 4)):
            a_end = TC_LANES_DEG[assign[i]]
            pts = [arc(a) for a in np.arange(8.0, a_end + 0.1, 8.0)] + [arc(a_end)]
            self.beh[i] = _Delayed(self, delay, Route(pts + [arc(a_end, TC_GRADER_R0)], speed=0.45,
                                                      final_yaw=math.radians(a_end) + math.pi, label="TO LANE"))
        yield from self._wait(lambda: self.beh[1].done, 15.0)
        self.beh[1] = Route([(3.2, -3.0), arc(lane24 - 6.0, 10.6), arc(lane24, 10.2), arc(lane24, TC_GRADER_R0)],
                            speed=0.50, final_yaw=math.radians(lane24) + math.pi, label="TO LANE")
        yield from self._wait(lambda: self._all_done((1, 2, 3, 4)), 120.0)
        self._step("Synchronized radial push - berm rising")
        self.team_v = 0.22

        def grader(i: int) -> Callable[[], Tuple[float, float]]:
            th = math.radians(TC_LANES_DEG[assign[i]])

            def fn():
                p = self.xy(i)
                r = math.hypot(p[0] - hx, p[1] - hy)
                if r - 0.67 <= TC_BLADE_STOP_R:
                    return 0.0, 0.0
                lat = -(p[0] - hx) * math.sin(th) + (p[1] - hy) * math.cos(th)
                yaw_des = th + math.pi + float(np.clip(0.8 * lat, -0.25, 0.25))
                return min(0.22, 0.6 * (r - 0.67 - TC_BLADE_STOP_R) + 0.04), 2.0 * wrap_pi(yaw_des - self.yaw(i))
            return fn

        for i in (1, 2, 3, 4):
            self.beh[i] = Func(grader(i), label="GRADE")

        def seated():
            return all(math.hypot(*(self.xy(i) - np.array([hx, hy]))) - 0.67 <= TC_BLADE_STOP_R + 0.03
                       for i in (1, 2, 3, 4))
        yield from self._wait(seated, 60.0)
        self.team_v = 0.0
        yield from self._wait(lambda: float(np.min(self.fill)) > 0.97 * float(np.min(self.fill_target)), 15.0)
        self.fill_target[:] = np.maximum(self.fill_target, 1.0 * (self.rock_lane_progress() > 0.55))
        yield from self._wait(lambda: float(np.mean(self.fill)) > 0.98 * float(np.mean(self.fill_target)), 15.0)
        self.flags["berm_done"] = float(np.mean(self.fill)) > 0.85
        self._step(f"Protective berm {np.mean(self.fill) * 100:.0f}% - graders retreat")
        for i in (1, 2, 3, 4):
            th = math.radians(TC_LANES_DEG[assign[i]])
            self.beh[i] = Route([(hx + 7.6 * math.cos(th), hy + 7.6 * math.sin(th))], speed=0.35, reverse=True,
                                label="RETREAT")
        yield from self._wait(lambda: self._all_done((1, 2, 3, 4)), 25.0)
        yield from self._sleep(1.0)

    def _p5(self) -> Iterator[None]:
        self.set_target("g", 2)
        self.focus = np.array([TC_TRUSS_START[0], TC_TRUSS_START[1], TC_BASE + 1.0])
        self._step("svc_1 to the truss front cradle")
        p6 = self.xy(6)
        if math.hypot(p6[0] - 5.0, p6[1] + 9.0) > 0.2:
            self.beh[6] = _Seq([Route([(p6[0], p6[1] - 0.9)], speed=0.3, reverse=True),
                                Route([(3.4, -13.3), (5.0, -11.0), (5.0, -9.0)], speed=0.45, final_yaw=math.pi)],
                               label="TO CRADLE")
        else:
            self.beh[6] = Route([(5.0, -9.0)], speed=0.2, final_yaw=math.pi, label="TO CRADLE")
        self.beh[5] = Route([(12.0, -9.0)], speed=0.2, final_yaw=math.pi, label="STATION")
        yield from self._wait(lambda: self._all_done((5, 6)), 90.0)
        self._step("Cradle pins latched - lifting truss")
        self.latch_truss()
        yield from self._sleep(1.6)
        self.lift_target = {5: TC_TRUSS_LIFT, 6: TC_TRUSS_LIFT}
        yield from self._sleep(3.6)
        self._step("Tandem transport - formation corridor")
        gx, gy = TC_TRUSS_GOAL
        (ax, ay), (bx, by) = TC_TRUSS_PATH[-2], TC_TRUSS_PATH[-1]
        u = np.array([bx - ax, by - ay]) / math.hypot(bx - ax, by - ay)
        svc_route = list(TC_TRUSS_PATH[1:]) + [(gx + 3.5 * u[0], gy + 3.5 * u[1])]
        lead = Route(svc_route, speed=0.30, label="TRUSS LEAD")
        self.beh[6] = lead
        d0 = float(np.linalg.norm(self.xy(6) - self.xy(5)))
        self.formation["drift_max"] = 0.0

        def follow():
            p5, p6 = self.xy(5), self.xy(6)
            dd = float(np.linalg.norm(p6 - p5))
            pin = self.d.site_xpos[self.truss_pin[6]][:2]
            yaw_des = math.atan2(pin[1] - p5[1], pin[0] - p5[0])
            v_lead = self.rovers[6].v_body
            v = v_lead + 1.5 * (dd - d0)
            return float(np.clip(v, -0.1, 0.45)), 2.0 * wrap_pi(yaw_des - self.yaw(5))

        self.beh[5] = Func(follow, label="TRUSS MASTER")
        self.team_v = 0.30
        disturbed = False
        while not lead.done:
            tp = self.d.xpos[self.truss][:2]
            self.focus = np.array([tp[0], tp[1], TC_BASE + 1.0])
            if not disturbed and tp[0] < 0.6:
                disturbed = True
                self.disturb_until = self.t + 2.4
                self.disturb_force = np.array([0.0, -170.0, 0.0])
                self._step("Soft-regolith slip - lateral drift! correcting")
            if disturbed and self.t > self.disturb_until + 3.0 and self.phase_step.startswith("Soft"):
                self._step("Formation re-aligned - drift corrected")
            yield
        self.beh[5] = Hold()
        self.team_v = 0.0
        self._step("At install site - lowering truss")
        self.lift_target = {5: -0.02, 6: -0.02}
        yield from self._sleep(4.0)
        self.release_truss()
        self.lift_target = {5: 0.0, 6: 0.0}
        self.flags["truss_installed"] = True
        self._step("Solar truss installed at Habitat B")
        yield from self._sleep(1.5)

    def _p6(self) -> Iterator[None]:
        self.set_target("r", 5)
        self._step("tug_1 to the Power Hub terminal")
        self.release_truss()
        p5, y5 = self.xy(5), self.yaw(5)
        tx, ty = TC_CABLE_ROUTE[0]
        back = p5 - 1.2 * np.array([math.cos(y5), math.sin(y5)])
        self.beh[5] = _Seq([Route([tuple(back)], speed=0.3, reverse=True),
                            Route([(tx - 0.2, -7.6), (tx, ty + 1.2), (tx, ty)], speed=0.45, final_yaw=0.5 * math.pi)],
                           label="TO TERMINAL")
        p6, y6 = self.xy(6), self.yaw(6)
        fwd = p6 + 0.9 * np.array([math.cos(y6), math.sin(y6)])
        sx, sy = TC_PEDESTAL[0] + 0.75, TC_PEDESTAL[1] - 0.40
        self.beh[6] = _Seq([Route([tuple(fwd)], speed=0.3),
                            Route([(fwd[0] - 0.2, -4.7), (-6.0, -4.75), (sx, -4.9)], speed=0.45,
                                  final_yaw=0.5 * math.pi)], label="TO STANDBY")
        self.focus = np.array([tx, ty, TC_BASE + 0.4])
        yield from self._wait(lambda: self.beh[5].done, 90.0)
        self._step("Laying HV power cable - clearance corridor")
        self.cable_active = True
        end = TC_CABLE_ROUTE[-1]
        self.beh[5] = Route(TC_CABLE_ROUTE[1:], speed=0.25, final_yaw=0.5 * math.pi, label="LAY CABLE")
        self.team_v = 0.25
        while not self.beh[5].done:
            o = self.d.site_xpos[self.outlet]
            self.focus = np.array([o[0], o[1], TC_BASE + 0.3])
            yield
        self.team_v = 0.0
        yield from self._wait(lambda: self.beh[6].done, 60.0)
        self._step("svc_1 picks the connector from the spool")
        self.set_target("r", 6)
        self.beh[6] = Route([(sx, sy)], speed=0.25, final_yaw=0.5 * math.pi, label="TO PEDESTAL")
        self.focus = np.array([TC_PEDESTAL[0], TC_PEDESTAL[1], TC_BASE + 0.7])
        yield from self._wait(lambda: self.beh[6].done, 30.0)
        plug = self.d.mocap_pos[self.mc_plug].copy() + np.array([0.0, 0.0, 0.06])
        sock = self.socket_point() + np.array([0.0, 0.0, 0.06])
        pre = sock + np.array([0.30, 0.0, 0.0])
        up = np.array([0.0, 0.0, 0.20])
        self.arm_go("jcart", plug + up, 3.0)
        self.arm_go("cart", plug, 1.8)
        self.arm_go("call", lambda: self._grab("plug"), 0.0)
        self.arm_go("cart", plug + up, 1.6)
        self.arm_go("jcart", pre + up * 0.5, 3.0)
        self.arm_go("cart", pre, 1.6)
        self.arm_go("cart", sock, 2.6)
        self.arm_go("call", lambda: self._release("socket"), 0.0)
        self.arm_go("cart", sock + np.array([0.0, 0.0, 0.18]), 1.4)
        self.arm_go("joint", np.array(ARM_STOW), 3.0)
        yield from self._wait(lambda: self.plug_at == "grip", 30.0)
        self._step("Connector aligned to the receptacle gate")
        yield from self._wait(lambda: self.plug_at == "socket", 30.0)
        self.mated = True
        self.flags["online"] = True
        self._step("Mated - Habitat B ONLINE (beacon green)")
        self.focus = np.array([TC_HAB_B_C[0], TC_HAB_B_C[1], TC_BASE + 1.5])
        yield from self._wait(lambda: not self.arm_busy, 20.0)
        yield from self._sleep(3.0)

    # ------------------------------------------------------------------ overlays (simulator-agnostic dict)
    def overlay(self, lat: float, horizon: float) -> Dict[str, object]:
        d = self.d
        z0 = TC_BASE
        out: Dict[str, object] = {"phase": self.phase, "team": list(self.team())}
        bp = d.xpos[self.boulder].copy()
        bv = d.qvel[self.boulder_v:self.boulder_v + 3].copy()
        clear = self.boulder_clear_dist()
        v_plan = np.array([self.team_v, 0.0]) if self.push["active"] else bv[:2]
        taus = np.linspace(0.0, horizon, 12)
        ghost = [(bp[0] + v_plan[0] * t_, bp[1] + v_plan[1] * t_) for t_ in taus]
        k_lat = int(np.argmin(np.abs(taus - lat)))
        out["pad"] = {"c": TC_PAD_C, "r": TC_RING_R, "clear": clear, "status": 0 if clear > 0 else (1 if clear > -2.0 else 2)}
        out["boulder"] = {"pos": bp, "half": TC_BOULDER_HALF, "yaw": yaw_from_mat(d.xmat[self.boulder].reshape(3, 3)),
                          "ghost": ghost, "k_lat": k_lat, "flagged": self.flags["monolith_flagged"]}
        out["push"] = {"share": list(self.push["share"]), "contact": list(self.push["contact"]),
                       "total": float(self.push["total"]), "need": BREAKAWAY_N,
                       "ok": float(self.push["total"]) >= BREAKAWAY_N * 0.98, "active": self.push["active"]}
        out["spoil"] = {"c": TC_SPOIL_C, "half": TC_SPOIL_HALF}
        pills = []
        gap, pair = self.min_rover_gap()
        for i in range(self.n):
            p = d.xpos[self.rovers[i].body_id]
            near = min(float(np.linalg.norm(self.xy(i) - self.xy(j))) for j in range(self.n) if j != i)
            lvl = 0 if near > 1.6 else (1 if near > 1.15 else 2)
            pills.append({"i": i, "pos": p.copy(), "yaw": self.yaw(i), "level": lvl, "near": near})
        out["pills"] = pills
        out["keepout_min"] = gap
        if self.phase == 3:
            bid = self.rovers[6].body_id
            R = d.xmat[bid].reshape(3, 3)
            base = d.xpos[bid] + R @ np.array(ARM_BASE_LOCAL)
            bay, _ = self._bay_pose(1)
            g = d.site_xpos[self.grip]
            lat_err = math.hypot(g[0] - bay[0], g[1] - bay[1])
            out["oru"] = {"base": base, "reach": ARM_REACH, "bay": bay, "grip": g.copy(), "lat_err": lat_err,
                          "inserting": self.oru_at["b"] == "grip", "ok": lat_err < 0.05,
                          "reach_ok": self.arm_reach_ok(bay + np.array([0, 0, ORU_HANDLE_DZ])),
                          "rack": [self._rack_pose(0), self._rack_pose(1)]}
        if self.phase == 4:
            out["berm"] = {"c": TC_HAB_B_C, "r": TC_BERM_R, "arc": TC_BERM_ARC_DEG, "lanes": TC_LANES_DEG,
                           "fill": self.fill.tolist(), "stop_r": TC_BLADE_STOP_R}
        if self.phase == 5:
            out["truss"] = {"path": TC_TRUSS_PATH, "drift": self.formation["drift"], "status": self.formation["status"],
                            "pos": d.xpos[self.truss].copy(), "tol": 0.35, "latched": self.truss_latched}
        if self.phase == 6:
            g = d.site_xpos[self.grip]
            sock = self.socket_point()
            plug = d.mocap_pos[self.mc_plug].copy()
            err = float(np.linalg.norm(plug - sock))
            out["cable"] = {"route": TC_CABLE_ROUTE, "socket": sock, "plug": plug, "err": err, "mated": self.mated,
                            "laid": len(self.laid), "gate_ok": err < 0.06 or self.mated, "carrying": self.plug_at == "grip"}
        return out

    # ------------------------------------------------------------------ telemetry helpers
    def payload(self) -> np.ndarray:
        """Active payload position for SCHEMA payload_x/y/z (boulder / ORU / berm rocks / truss / plug)."""
        d = self.d
        if self.phase <= 2:
            return d.xpos[self.boulder].copy()
        if self.phase == 3:
            key = "b" if self.oru_at["a"] in ("rack0", "rack1") else "a"
            return d.mocap_pos[self.mc_oru[key]].copy()
        if self.phase == 4:
            return np.mean([d.xpos[b] for b in self.rocks], axis=0)
        if self.phase == 5:
            return d.xpos[self.truss].copy()
        return d.mocap_pos[self.mc_plug].copy()

    def cable_length(self) -> float:
        return float(self.d.ten_length[self.tendon]) if (self.laid or self.cable_active) else 0.0

    def team_force(self) -> float:
        return float(sum(abs(self.drive_force[i]) for i in self.team()))

    def summary(self) -> Dict[str, object]:
        return {
            "phase": self.phase, "phase_title": TC_PHASE_TITLES[self.phase - 1], "step": self.phase_step,
            "target": self.target_label(), "boulder_clear_m": round(self.boulder_clear_dist(), 3),
            "push_force_n": round(float(self.push["total"]), 1), "berm_fill": round(float(np.mean(self.fill)), 3),
            "oru_swapped": bool(self.flags["oru_swapped"]), "truss_drift_m": round(float(self.formation["drift"]), 3),
            "cable_laid_m": round(self.cable_length(), 2), "habitat_b_online": bool(self.mated),
            "min_soc": round(float(np.min(self.soc)), 3), "max_motor_temp_c": round(max(mm.temp for mm in self.motors), 1),
        }


TC_ROCK_R0_EFF = 7.45


class _Delayed(Behavior):
    def __init__(self, sysm: ColonySystem, delay: float, inner: Behavior):
        self.t_go = sysm.t + delay
        self.inner = inner
        self.label = inner.label
        self.done = False

    def command(self, rig, i):
        if rig.t < self.t_go:
            return 0.0, 0.0
        v, w = self.inner.command(rig, i)
        self.done = self.inner.done
        return v, w


class _Seq(Behavior):
    def __init__(self, items: List[Behavior], label: str = "SEQ"):
        self.items = items
        self.k = 0
        self.label = label
        self.done = False

    def command(self, rig, i):
        while self.k < len(self.items):
            v, w = self.items[self.k].command(rig, i)
            if not self.items[self.k].done:
                return v, w
            self.k += 1
        self.done = True
        return 0.0, 0.0
