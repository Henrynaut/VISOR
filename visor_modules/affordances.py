"""
AffordancePlanner: simulator-agnostic 3D overlay specs (paths, ghosts, docking
gate, sway envelope, drop-zone reticle). Consumes duck-typed sim state so STP
tools can fill the same bundle without importing MuJoCo.
"""

from __future__ import annotations

import math
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

from visor_modules.config import (
    BOOM_LEN,
    BOOM_PITCH_RANGE,
    BOOM_TIP_DROP,
    BOOM_YAW_RANGE,
    CABLE_RANGE,
    CARRIER_BED,
    CHOCK_SAFE,
    CRANE_BOOM_Z,
    CRANE_TURRET_Z,
    G_LUNAR,
    HOIST_TENSION_LIMIT,
    HOOK_ABOVE_COM,
    HOOK_MASS,
    PAYLOAD_MASS,
    PAYLOAD_R,
    TC_RIDE_H,
    TRAJ_DT,
    TRAJ_HORIZON_S,
    WHEEL_R,
    WHEEL_Z,
    wheels_to_vw,
)
from visor_modules.dynamics import (
    Forecaster,
    predict_docking_alignment,
    predict_pendulum,
    predict_trailer_kinematic,
    predict_trajectory_kinematic,
)
from visor_modules.state import OverlayBundle, RoverState


class AffordancePlanner:
    """Computes the overlay dict consumed by OverlayRenderer / bridges."""

    def __init__(self) -> None:
        self.sim = None

    def horizon_s(self) -> float:
        return max(TRAJ_HORIZON_S, self.sim.fleet.latency_s + 1.0)

    def _vw_schedule(self, rover: RoverState, n: int) -> Tuple[np.ndarray, np.ndarray]:
        if (
            rover.index == self.sim.fleet.selected
            and rover.cmd.mode == "MANUAL"
            and self.sim.delay_mode == "SIM"
        ):
            sched = self.sim.delay.schedule(self.sim.time, self.sim.fleet.latency_s, n, TRAJ_DT)
            v = np.array([o.v if o.drive_active else 0.0 for o in sched])
            w = np.array([o.w if o.drive_active else 0.0 for o in sched])
            return v, w
        if rover.vw_cmd is not None:            # body-frame velocity-driven rovers (Scenario C)
            v, w = rover.vw_cmd
        else:
            v, w = wheels_to_vw(rover.cmd.left, rover.cmd.right)
        if abs(v) < 0.05 and rover.speed > 0.05:
            v = rover.v_body
        return np.full(n, v), np.full(n, w)

    def compute(self, sim) -> dict:
        self.sim = sim
        lat = self.sim.fleet.latency_s
        horizon = self.sim.horizon_s()
        n = max(2, int(round(horizon / TRAJ_DT)))
        idx_lat = min(n - 1, max(0, int(round(lat / TRAJ_DT)) - 1))
        # Outer uncertainty boundary grows strictly with latency (+ learned radius).
        unc = 0.10 + 0.12 * lat
        ov: Dict[str, object] = {"rovers": {}, "n": n, "idx_lat": idx_lat}
        for rover in self.sim.fleet.rovers:
            v_seq, w_seq = self.sim._vw_schedule(rover, n)
            half_w = 0.55 + 0.12 * abs(float(v_seq[0]))
            center, yaws, widths = predict_trajectory_kinematic(
                rover.pos, rover.yaw, v_seq, w_seq, half_w
            )
            if rover.index == self.sim.fleet.selected:
                learned = self.sim.forecaster.rover_path(np.asarray(self.sim.telemetry_window), horizon)
                if learned is not None and len(learned[0]) >= 2:
                    center, widths = learned[0], learned[1]
                    unc = max(unc, float(np.mean(widths[: idx_lat + 1])))
            if lat <= 1e-6:
                gpos, gyaw = rover.pos.copy(), rover.yaw
            else:
                gpos, gyaw = center[idx_lat].copy(), float(yaws[idx_lat])
            if rover.vw_cmd is not None:
                gpos[2] = self.sim.terrain.height(gpos[0], gpos[1]) + TC_RIDE_H
            else:
                gpos[2] = self.sim.terrain.height(gpos[0], gpos[1]) - WHEEL_Z + WHEEL_R
            ov["rovers"][rover.index] = {
                "center": center, "yaws": yaws, "widths": widths, "ghost": (gpos, gyaw),
                "v": float(v_seq[0]), "w": float(w_seq[0]),
            }
            if rover.variant == "tractor" and self.sim.trailer is not None:
                tp = predict_trailer_kinematic(rover.pos, rover.yaw, self.sim.trailer.psi, v_seq, w_seq)
                ov["trailer"] = tp
                ov["dock"] = predict_docking_alignment(tp, float(v_seq[0]), self.sim.world.berms, idx_lat)
        ov["unc_margin"] = unc
        colony = getattr(self.sim, "colony", None)
        if colony is not None:
            ov["colony"] = colony.overlay(lat, horizon)
        if self.sim.crane is not None:
            t0 = time.perf_counter()
            ov["crane"] = self.sim._crane_forecast(lat, horizon)
            self.sim.pendulum_ms = 1000.0 * (time.perf_counter() - t0)
        return ov

    def _boom_tip_plan(self, taus: np.ndarray) -> np.ndarray:
        """Boom-tip world positions along the commanded slew / luff (servo lag 0.22 s)."""
        c = self.sim.crane
        lander = self.sim.data.xpos[c.lander]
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
        c = self.sim.crane
        n = max(2, int(round(horizon / TRAJ_DT)))
        k_lat = min(n - 1, max(0, int(round(lat / TRAJ_DT)) - 1))
        taus_half = np.arange(2 * n + 1) * (0.5 * TRAJ_DT)
        pivots = self.sim._boom_tip_plan(taus_half)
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
        bed_c = self.sim.data.geom_xpos[bed].copy()
        bed_m = self.sim.data.geom_xmat[bed].reshape(3, 3).copy()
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



    def plan(self, sim) -> OverlayBundle:
        ov = self.compute(sim)
        return OverlayBundle(
            rovers=ov.get("rovers", {}),
            trailer=ov.get("trailer"),
            dock=ov.get("dock"),
            crane=ov.get("crane"),
            colony=ov.get("colony"),
            n=int(ov.get("n", 0)),
            idx_lat=int(ov.get("idx_lat", 0)),
            unc_margin=float(ov.get("unc_margin", 0.1)),
        )
