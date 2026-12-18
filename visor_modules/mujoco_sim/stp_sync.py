"""
MuJoCo -> Space Teams PRO frame extraction (hybrid backend).

MuJoCo is the single physics kernel; this module reads the post-step ``MjData`` of a
``VisorSim`` and packs the poses, articulation joints and VISOR overlay digest into an
:class:`~visor_modules.bridges.stp_bridge.STPFramePacket` that STP replays kinematically.
It lives under ``mujoco_sim/`` because it reads ``MjData``; the packet / transport classes
stay in ``bridges/stp_bridge.py`` (no ``mujoco`` import there).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import mujoco
import numpy as np

from visor_modules.bridges.stp_bridge import (
    STPFramePacket,
    colony_articulation,
    crane_articulation,
    make_entity,
    make_ghost,
    quat_wxyz_from_yaw,
    status_name,
    trailer_articulation,
    visor_pos_to_ue_cm,
)
from visor_modules.config import HITCH_X
from visor_modules.mujoco_sim.scenarios import STP_ENTITY_MAP, STP_ROVER_ENTITY


class FramePacketBuilder:
    """Builds one ``STPFramePacket`` per call from a ``VisorSim`` (``seq`` auto-increments)."""

    def __init__(self, sim: Any, datum_offset_cm: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.sim = sim
        self.datum = tuple(datum_offset_cm)
        self.seq = 0
        m = sim.model
        self.bodies: Dict[str, int] = {}
        for eid, (body, _actor) in STP_ENTITY_MAP[sim.scenario].items():
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body)
            if bid < 0:
                raise KeyError(f"STP entity {eid!r}: MuJoCo body {body!r} not found in scenario {sim.scenario!r}")
            self.bodies[eid] = bid
        self._res = np.zeros(6)

    # -- pieces -------------------------------------------------------------

    def _entities(self) -> Dict[str, Dict[str, list]]:
        sim, m, d = self.sim, self.sim.model, self.sim.data
        out: Dict[str, Dict[str, list]] = {}
        for eid, bid in self.bodies.items():
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, bid, self._res, 0)
            # res = (rot, lin) of the body COM in world axes -> velocity of the body-frame origin
            v = self._res[3:] + np.cross(self._res[:3], d.xpos[bid] - d.xipos[bid])
            out[eid] = make_entity(d.xpos[bid], d.xquat[bid], v, self.datum)
        return out

    def _articulations(self) -> Dict[str, Dict[str, Any]]:
        sim = self.sim
        out: Dict[str, Dict[str, Any]] = {}
        if sim.trailer is not None:
            out["trailer"] = trailer_articulation(sim.trailer.psi, sim.trailer.pitch)
        if sim.crane is not None:
            c = sim.crane
            out["crane"] = crane_articulation(c.boom_yaw, c.boom_pitch, c.cable, c.latched, c.tension,
                                              c.tip, c.top, self.datum)
        if sim.colony is not None:
            cs = sim.colony
            d = sim.data
            arm_q = [float(d.qpos[qa]) for qa in cs.arm_q]
            out["colony"] = colony_articulation(
                arm_q, cs.cable_length(), cs.mated,
                d.mocap_pos[cs.mc_head], d.mocap_pos[cs.mc_plug], self.datum)
        return out

    def _overlays(self) -> Dict[str, Any]:
        sim, d, dat = self.sim, self.sim.data, self.datum
        ov = sim.overlay
        ghosts: Dict[str, Dict[str, list]] = {}
        out: Dict[str, Any] = {"uncertainty_m": round(float(ov.get("unc_margin", 0.0)), 3), "ghosts": ghosts}

        rover_ids = STP_ROVER_ENTITY[sim.scenario]
        for idx, r in ov.get("rovers", {}).items():
            eid = rover_ids.get(int(idx))
            if eid is not None:
                gpos, gyaw = r["ghost"]
                ghosts[eid] = make_ghost(gpos, quat_wxyz_from_yaw(gyaw), dat)

        tp, tr = ov.get("trailer"), sim.trailer
        if tp is not None and tr is not None:
            bid = self.bodies["trailer_0"]
            if sim.fleet.latency_s <= 1e-6:
                ghosts["trailer_0"] = make_ghost(d.xpos[bid], d.xquat[bid], dat)
            else:
                k = int(ov["idx_lat"])
                th0 = float(tp["rover_yaw"][k])
                hx = float(tp["rover_xy"][k][0]) + HITCH_X * math.cos(th0)   # hitch point = trailer body origin
                hy = float(tp["rover_xy"][k][1]) + HITCH_X * math.sin(th0)
                now = d.xpos[bid]
                hz = float(now[2]) - sim.terrain.height(now[0], now[1]) + sim.terrain.height(hx, hy)
                ghosts["trailer_0"] = make_ghost((hx, hy, hz), quat_wxyz_from_yaw(float(tp["trailer_yaw"][k])), dat)

        dk = ov.get("dock")
        if dk is not None and tr is not None:
            out["dock_gate"] = {   # signed errors in the UE frame (+y right, yaw clockwise-positive)
                "status": status_name(dk["status"]),
                "pred_lat_err_cm": round(-100.0 * float(dk["pred_lat_err"]), 2),
                "pred_yaw_err_deg": round(-math.degrees(float(dk["pred_yaw_err"])), 3),
                "gap_cm": round(100.0 * float(tr.dock_gap), 2),
                "lat_err_cm": round(-100.0 * float(tr.dock_lat), 2),
                "yaw_err_deg": round(-math.degrees(float(tr.dock_yaw)), 3),
                "docked": bool(tr.docked),
            }

        cf, c = ov.get("crane"), sim.crane
        if cf is not None and c is not None:
            pid = self.bodies["payload_0"]
            ghosts["payload_0"] = make_ghost(cf["ghost_center"], d.xquat[pid], dat)  # orientation held
            out["sway_cone"] = {
                "apex_cm": [round(float(v), 2) for v in visor_pos_to_ue_cm(c.tip, dat)],
                "half_angle_deg": round(math.degrees(float(cf["theta_env"])), 3),
                "length_m": round(float(cf["L_eff"]), 3),
                "sway_deg": round(math.degrees(math.hypot(*c.sway)), 3),
            }
            out["drop_reticle"] = {
                "pos_cm": [round(float(v), 2) for v in visor_pos_to_ue_cm(cf["reticle"], dat)],
                "bed_fit_status": status_name(cf["status"]),
                "dist_to_bed_center_m": round(float(cf["dist_bed"]), 3),
            }

        col = ov.get("colony")
        if col is not None and sim.colony is not None:
            bd = col.get("boulder")
            if bd is not None and "boulder_0" in self.bodies and bd.get("ghost"):
                g = bd["ghost"][min(int(bd.get("k_lat", 0)), len(bd["ghost"]) - 1)]
                gz = float(bd["pos"][2])
                ghosts["boulder_0"] = make_ghost((g[0], g[1], gz), quat_wxyz_from_yaw(float(bd["yaw"])), dat)
            truss = col.get("truss")
            if truss is not None and "truss_0" in self.bodies:
                out["formation_drift"] = {
                    "drift_m": round(float(truss.get("drift", 0.0)), 3),
                    "status": status_name(truss.get("status", 0)),
                    "tol_m": round(float(truss.get("tol", 0.35)), 3),
                }
            out["mission"] = {
                "phase": int(col.get("phase", sim.colony.phase)),
                "habitat_b_online": bool(sim.colony.mated),
                "pad_clear_m": round(float(col.get("pad", {}).get("clear", 0.0)), 3),
            }
        return out

    # -- public -------------------------------------------------------------

    def build(self) -> STPFramePacket:
        sim = self.sim
        pkt = STPFramePacket(
            seq=self.seq,
            sim_time_s=sim.time,
            scenario=sim.scenario,
            mode="VISOR" if sim.visor_on else "BASELINE",
            latency_s=sim.fleet.latency_s,
            entities=self._entities(),
            articulations=self._articulations(),
            overlays=self._overlays(),
        )
        self.seq += 1
        return pkt

    def hello(self, rate_hz: float) -> Dict[str, Any]:
        """Start-up announcement (``type: "hello"``) naming the manifest / DEM STP should load."""
        s = self.sim.scenario
        return {"scenario": s, "manifest": f"{s}_manifest.json", "dem": f"{s}_dem.npy", "rate_hz": rate_hz}
