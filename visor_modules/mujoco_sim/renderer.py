"""
OverlayRenderer (mjvGeom affordances, castshadow=0), HiDPI HudRenderer,
VisorRenderer 3-pass compositor, and the interactive GLFW VisorApp.
All mjr_overlay HUD strings stay pure ASCII.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import mujoco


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
    IDLE_SPEED,     KEY_ESCAPE, KEY_F1, KEY_F2, KEY_F3, KEY_F4, KEY_LBRACKET, KEY_LSHIFT,
    KEY_RBRACKET, KEY_RSHIFT, KEY_SPACE, KEY_TAB, LANDER_XY, LATENCY_DEFAULT,
    TC_BASE, TC_GROUPS, TC_N_PHASES, TC_PHASE_SHORT, TC_ROVER_HALF, TC_ROVER_NAMES,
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

from visor_modules.state import CameraState, OperatorInput, UIRect
from visor_modules.mujoco_sim.controller import VisorSim
from visor_modules.mujoco_sim.scenarios import discover_moonbot_xmls  # noqa: F401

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
    if sim.scenario == "colony":
        return rover.index == sim.fleet.selected and moving, False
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
    colony = sim.colony is not None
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
        if moving and lat > 1e-6 and not colony:
            draw_swept_ribbon(scn, drape, rf["center"], rf["yaws"], k_lat, 0.62 if selected else 0.45,
                              a0=0.22 if selected else 0.10, a1=0.06 if selected else 0.03)
        if moving and not colony:
            draw_prediction_arc(scn, drape, rf["center"], k_lat, selected=selected)
        if colony:
            continue  # compact pill envelopes + phase overlays drawn below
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
    if not colony:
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
    if sim.colony is not None and "colony" in ov:
        _draw_colony_overlays(scn, sim, ov["colony"], drape, pip)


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


def _draw_colony_overlays(scn, sim: VisorSim, cf, drape: _Drape, pip: bool = False) -> None:
    """Scenario C VISOR affordances: pad ring, push ghosts, pills, ORU/berm/truss/cable cues."""
    hx, hy = TC_ROVER_HALF
    # Inter-rover rounded-pill keep-outs (compact utility chassis, not LTV envelopes).
    team = set(cf.get("team", []))
    for pill in cf.get("pills", []):
        i = int(pill["i"])
        if pip and i == sim.fleet.selected:
            continue
        lvl = int(pill["level"])
        selected = i in team or i == sim.fleet.selected
        a = (0.75 if selected else 0.28) * (1.0 if lvl < 2 else 1.15)
        col = risk_rgba(lvl, a)
        p = pill["pos"]
        env = [((p[0], p[1], pill["yaw"], max(hx - 0.12, 0.18), hy + 0.18))]
        draw_envelope(scn, drape, env, col, 0.011 if selected else 0.008)
        if selected and lvl > 0:
            outer = [(env[0][0], env[0][1], env[0][2], env[0][3], env[0][4] + 0.12)]
            draw_envelope(scn, drape, outer, risk_rgba(lvl, 0.40), 0.008, dashed=True, n_arc=10)

    pad = cf.get("pad")
    if pad is not None:
        col = risk_rgba(int(pad["status"]), 0.88)
        draw_draped_ring(scn, drape, pad["c"][0], pad["c"][1], pad["r"], col, 48, 0.014)
        _add_label(scn, drape.p(pad["c"][0] + pad["r"] + 0.4, pad["c"][1], 0.25),
                   f"pad clear {pad['clear']:+.2f} m")

    bd = cf.get("boulder")
    if bd is not None and bd.get("flagged"):
        bp, half, yaw = bd["pos"], bd["half"], bd["yaw"]
        mat = rot_z(yaw)
        draw_box_wire(scn, bp, mat, half, (1.0, 0.78, 0.20, 0.85), 1.8)
        ghost = bd.get("ghost") or []
        k_lat = int(bd.get("k_lat", 0))
        for k in range(0, min(len(ghost) - 1, max(k_lat, 1))):
            if k % 2:
                continue
            a, b = ghost[k], ghost[k + 1]
            f = k / max(k_lat, 1)
            _add_capsule(scn, drape.p(a[0], a[1], 0.06), drape.p(b[0], b[1], 0.06),
                         0.018, (0.25, 0.95, 0.85, 0.80 - 0.35 * f))
        for k in range(k_lat + 2, len(ghost), 3):
            g = ghost[k]
            _add_sphere(scn, drape.p(g[0], g[1], 0.08), 0.05, (0.25, 0.95, 0.85, 0.22))

    push = cf.get("push")
    if push is not None and (push.get("active") or any(push.get("contact") or [])):
        shares = push.get("share") or []
        contacts = push.get("contact") or []
        for j, i in enumerate((1, 2, 3, 4)):
            if j >= len(shares):
                break
            p = sim.data.xpos[sim.fleet.rovers[i].body_id]
            ok = bool(contacts[j]) if j < len(contacts) else False
            frac = float(np.clip(shares[j], 0.0, 1.2))
            col = (0.20, 1.0, 0.45, 0.90) if (ok and push.get("ok")) else risk_rgba(0 if frac > 0.6 else 1, 0.85)
            tip = drape.p(p[0] + 0.55, p[1], 0.55 + 0.55 * frac)
            _add_capsule(scn, drape.p(p[0] + 0.55, p[1], 0.15), tip, 0.035, col)
        need = float(push.get("need", 0.0))
        tot = float(push.get("total", 0.0))
        if bd is not None:
            hz = float(bd["half"][2])
            _add_label(scn, np.asarray(bd["pos"]) + np.array([0, 0, hz + 0.55]),
                       f"push {tot:.0f}/{need:.0f} N")

    spoil = cf.get("spoil")
    if spoil is not None and bd is not None:
        sc, sh = spoil["c"], spoil["half"]
        draw_rect_outline(scn, drape.p(sc[0], sc[1], 0.04), np.eye(3), sh[0], sh[1],
                          (0.35, 0.85, 1.0, 0.45), 0.010, dashed=6)

    oru = cf.get("oru")
    if oru is not None:
        base = np.asarray(oru["base"], dtype=float)
        reach = float(oru["reach"])
        # Grounded planar reach ring (no opaque dome).
        draw_draped_ring(scn, drape, base[0], base[1], reach, (0.25, 0.85, 1.0, 0.55), 40, 0.010, dashed=True)
        bay = np.asarray(oru["bay"], dtype=float)
        grip = np.asarray(oru["grip"], dtype=float)
        ok = bool(oru.get("ok"))
        col = (0.20, 1.0, 0.45, 0.95) if ok else (0.95, 0.75, 0.15, 0.90)
        # Green ORU insertion corridor: thin vertical gate into the bay (not a red shell).
        for sy in (-0.12, 0.12):
            a = bay + np.array([-0.05, sy, 0.02])
            b = bay + np.array([-0.05, sy, 0.28])
            _add_capsule(scn, a, b, 0.012, col)
        _add_capsule(scn, bay + np.array([-0.05, -0.12, 0.28]), bay + np.array([-0.05, 0.12, 0.28]), 0.012, col)
        _add_capsule(scn, grip, bay + np.array([0, 0, 0.12]), 0.010, list(col[:3]) + [0.55])
        _add_label(scn, bay + np.array([0, 0, 0.42]), "ORU corridor" + (" OK" if ok else ""))

    berm = cf.get("berm")
    if berm is not None:
        cxy, r = berm["c"], float(berm["r"])
        a0, a1 = berm["arc"]
        fills = berm.get("fill") or []
        n = 36
        pts = []
        for i in range(n + 1):
            ang = math.radians(a0 + (a1 - a0) * i / n)
            pts.append(drape.p(cxy[0] + r * math.cos(ang), cxy[1] + r * math.sin(ang), 0.05))
        mean_f = float(np.mean(fills)) if fills else 0.0
        col = (0.25, 0.95, 0.55, 0.85) if mean_f > 0.85 else (0.95, 0.75, 0.20, 0.80)
        for i in range(n):
            _add_capsule(scn, pts[i], pts[i + 1], 0.016, col)
        stop_r = float(berm.get("stop_r", r))
        for lane in berm.get("lanes") or []:
            th = math.radians(float(lane))
            p0 = drape.p(cxy[0] + (stop_r + 0.2) * math.cos(th), cxy[1] + (stop_r + 0.2) * math.sin(th), 0.04)
            p1 = drape.p(cxy[0] + (stop_r + 2.8) * math.cos(th), cxy[1] + (stop_r + 2.8) * math.sin(th), 0.04)
            _dashed(scn, [p0, p1], 0.008, (0.85, 0.90, 1.0, 0.40))
        _add_label(scn, drape.p(cxy[0] + r * 0.7, cxy[1] + r * 0.7, 0.35), f"berm {mean_f * 100:.0f}%")

    truss = cf.get("truss")
    if truss is not None:
        path = truss.get("path") or []
        if len(path) >= 2:
            pts = [drape.p(x, y, 0.05) for x, y in path]
            st = int(truss.get("status", 0))
            col = risk_rgba(st, 0.80)
            for i in range(len(pts) - 1):
                _add_capsule(scn, pts[i], pts[i + 1], 0.020, list(col[:3]) + [0.35])
                # Formation corridor shoulders (+/- tol).
                dx, dy = path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]
                L = math.hypot(dx, dy) + 1e-9
                nx, ny = -dy / L, dx / L
                tol = float(truss.get("tol", 0.35))
                for s in (-tol, tol):
                    a = drape.p(path[i][0] + s * nx, path[i][1] + s * ny, 0.04)
                    b = drape.p(path[i + 1][0] + s * nx, path[i + 1][1] + s * ny, 0.04)
                    _dashed(scn, [a, b], 0.008, list(col[:3]) + [0.55])
        # Live lateral-drift alignment bar above the truss mid-span.
        tp = np.asarray(truss["pos"], dtype=float)
        drift = float(truss.get("drift", 0.0))
        st = int(truss.get("status", 0))
        bar_c = tp + np.array([0.0, 0.0, 0.55])
        _add_capsule(scn, bar_c + np.array([0, -0.55, 0]), bar_c + np.array([0, 0.55, 0]), 0.012,
                     (0.75, 0.80, 0.85, 0.55))
        tip = bar_c + np.array([0.0, float(np.clip(drift, -0.55, 0.55)), 0.0])
        _add_capsule(scn, bar_c, tip, 0.022, risk_rgba(st, 0.95))
        _add_sphere(scn, tip, 0.05, risk_rgba(st, 0.98))
        _add_label(scn, bar_c + np.array([0, 0, 0.25]), f"drift {drift:+.2f} m")

    cable = cf.get("cable")
    if cable is not None:
        route = cable.get("route") or []
        if len(route) >= 2:
            pts = [drape.p(x, y, 0.04) for x, y in route]
            for i in range(len(pts) - 1):
                _add_capsule(scn, pts[i], pts[i + 1], 0.018, (0.30, 0.90, 1.0, 0.35))
                dx, dy = route[i + 1][0] - route[i][0], route[i + 1][1] - route[i][1]
                L = math.hypot(dx, dy) + 1e-9
                nx, ny = -dy / L, dx / L
                for s in (-0.55, 0.55):
                    a = drape.p(route[i][0] + s * nx, route[i][1] + s * ny, 0.03)
                    b = drape.p(route[i + 1][0] + s * nx, route[i + 1][1] + s * ny, 0.03)
                    _dashed(scn, [a, b], 0.008, (0.30, 0.90, 1.0, 0.50))
        sock = np.asarray(cable["socket"], dtype=float)
        plug = np.asarray(cable["plug"], dtype=float)
        ok = bool(cable.get("gate_ok") or cable.get("mated"))
        col = (0.20, 1.0, 0.45, 0.95) if ok else (0.95, 0.70, 0.15, 0.90)
        # Green receptacle alignment gate (thin ring + corridor, no opaque shell).
        yz = np.array([[0, 0, 1.0], [0, 1.0, 0], [-1.0, 0, 0]])
        draw_circle_wire(scn, sock, yz, 0.12, col, 2.4, 28)
        draw_circle_wire(scn, sock, yz, 0.06, col, 1.8, 20)
        _add_capsule(scn, plug, sock, 0.012, list(col[:3]) + [0.65])
        _add_label(scn, sock + np.array([0.05, 0, 0.28]),
                   "Habitat B ONLINE" if cable.get("mated") else f"plug err {cable.get('err', 0):.2f} m")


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
        if sim.colony is not None:
            return "PILOT CAM - scout_1 MAST LiDAR"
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
        if sim.colony is not None:
            # scout_1 mast camera feeds Pilot Cam PiP (pan/tilt site frame).
            sid = sim.colony.mast_cam
            eye = sim.data.site_xpos[sid].copy()
            R = sim.data.site_xmat[sid].reshape(3, 3)
            fwd = R[:, 0]
            target = eye + fwd * 8.0 + R[:, 2] * 0.15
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
                OverlayRenderer().populate(scn, self.sim, pip=scn is self.scn_pip)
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
        if sim.colony is not None:
            cs = sim.colony
            rows.append(("Phase", f"{cs.phase}/{TC_N_PHASES}  {TC_PHASE_SHORT[cs.phase - 1]}"))
            rows.append(("Team", cs.target_label()))
            rows.append(("Health", f"SOC {np.min(cs.soc) * 100:.0f}%  Tmax {max(m.temp for m in cs.motors):.0f}C"))
        if sim.demo_active and sim.demo_phase and sim.colony is None:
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
        elif sim.colony is not None:
            cs = sim.colony
            for gi, (label, _members) in enumerate(TC_GROUPS):
                short = label.split()[0] if " " in label else label
                active = cs.target_group == gi
                rr.append((f"[ {short} ]", "colony_target", gi, on if active else off))
            rr.append(("[ Auto Demo ]", "auto", -1, (0.12, 0.40, 0.55) if sim.demo_active else (0.40, 0.22, 0.12)))
            rows.append(rr)
            pr = []
            for ph in range(1, TC_N_PHASES + 1):
                pr.append((f"[ {TC_PHASE_SHORT[ph - 1]} ]", "phase", ph,
                           on if cs.phase == ph else off))
            rows.append(pr)
            rr = []  # already appended; skip default append below
        else:
            who = "Carrier" if sim.scenario == "crane" else "Rover 1"
            rr.append((f"[ {who} ]", "rover", 0, on))
            rr.append(("[ Auto Demo ]", "auto", -1, (0.12, 0.40, 0.55) if sim.demo_active else (0.40, 0.22, 0.12)))
        if rr:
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
        elif sc == "colony":
            first = ["WASD nudge team/rover | 1-6 jump phase | Tab cycle sub-team | Space pause mission"]
        else:
            first = ["WASD drive | 1-3/Tab select | Space auto wander"]
        return first + [
            f"[/] RTT | B visor/baseline | T delay | X rays | {trial_key} trial | G rec CSV | F1-F4 scenario",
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
                if sim.colony is not None:
                    sim.colony.cycle_target()
                else:
                    sim.fleet.cycle()
            elif sim.colony is not None and key in tuple(K(str(d)) for d in range(1, 7)):
                self.settings.colony_phase = key - K("1") + 1
                self.pending_scenario = (sim.scenario, self.settings.auto_demo)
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
            elif key in (KEY_F1, KEY_F2, KEY_F3, KEY_F4):
                name = SCENARIOS[key - KEY_F1]
                if name == "colony":
                    self.settings.colony_phase = 1
                self.pending_scenario = (name, self.settings.auto_demo)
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
            name = SCENARIOS[hit.value]
            if name == "colony":
                self.settings.colony_phase = 1
            self.pending_scenario = (name, self.settings.auto_demo)
        elif hit.kind == "rover":
            sim.fleet.select(hit.value)
        elif hit.kind == "colony_target" and sim.colony is not None:
            sim.colony.set_target("g", hit.value)
        elif hit.kind == "phase" and sim.colony is not None:
            self.settings.colony_phase = hit.value
            self.pending_scenario = (sim.scenario, self.settings.auto_demo)
        elif hit.kind == "auto":
            if sim.scenario == "wander":
                sim.fleet.brake("AUTO")
            else:  # restart the deterministic scripted maneuver from reset
                if sim.colony is not None:
                    self.settings.colony_phase = 1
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


class OverlayRenderer:
    """mjvGeom affordance pass. Overlay geoms never cast shadows."""

    def populate(self, scn, sim: VisorSim, pip: bool = False) -> None:
        populate_overlay_geoms(scn, sim, pip=pip)

    def decorate(self, scn, sim: VisorSim) -> None:
        populate_world_decor(scn, sim)


class HudRenderer:
    """HiDPI HUD layout helpers shared by the live window and captures."""

    def __init__(self, renderer: "VisorRenderer"):
        self.renderer = renderer

    def draw(self, fb_w: int, fb_h: int, pip_vp) -> None:
        self.renderer._draw_hud(fb_w, fb_h, pip_vp)
