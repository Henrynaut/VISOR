"""
Maxon EC-i 52 electro-thermal stand-in, articulated trailer kinematics,
spherical-pendulum RK4 predictor, and the optional VISORPredictor seam.

Pure NumPy. Never import ``mujoco`` or ``glfw`` here.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .config import (
    CABLE_RANGE,
    DOCK_LAT_TOL,
    DOCK_YAW_TOL_DEG,
    G_LUNAR,
    HITCH_GAUGE_RED,
    HITCH_LIMIT,
    HITCH_X,
    TA_DOCK_FACE_X,
    TA_DOCK_Y,
    TERRAIN_HALF_X,
    TERRAIN_HALF_Y,
    TRAILER_HALF_W,
    TRAILER_HATCH_OFF,
    TRAILER_L,
    TRAJ_DT,
    WINDOW_STEPS,
    wrap_pi,
)

# Optional forecasting seam (PyTorch At-GRU + PINN). Never required.
try:  # pragma: no cover - optional dependency
    from forecasting import VISORPredictor  # type: ignore
except Exception:  # ImportError, missing torch, CUDA init failure, ...
    VISORPredictor = None  # type: ignore


def _segment_distance(X, Y, x0, y0, x1, y1):
    vx, vy = x1 - x0, y1 - y0
    seg_len2 = vx * vx + vy * vy + 1e-12
    t = np.clip(((X - x0) * vx + (Y - y0) * vy) / seg_len2, 0.0, 1.0)
    return np.hypot(X - (x0 + t * vx), Y - (y0 + t * vy))


class MaxonECi52:
    """
    Temporary Maxon EC-i 52 (24 V, 9.42 A max continuous) current-from-torque
    + 1st-order lumped thermal ODE.

    # TODO(P1-AtGRU): replace with forecasting/motor_model.py
    """

    V_NOM = 24.0
    I_MAX_CONT = 9.42
    I_PEAK = 3.0 * 9.42      # driver current limit
    KT = 0.0412              # N*m/A (illustrative 24 V winding)
    R_TERM = 0.22            # ohm
    I_NOLOAD = 0.35          # A
    R_TH = 3.0               # K/W lumped (9.42 A continuous -> ~84 C at 25 C amb)
    TAU_TH = 45.0            # s (accelerated lumped winding+housing)
    T_AMB = 25.0             # C (thermally controlled drive bay)
    T_LIMIT = 85.0

    TAU_FILT = 0.15          # s driver current-sense filter

    def __init__(self, gear: float, eta: float):
        self.gear = gear
        self.eta = eta
        self.current = self.I_NOLOAD
        self.temp = self.T_AMB
        self.torque = 0.0  # filtered |output torque|

    def current_from_torque(self, tau_out: float) -> float:
        i = abs(tau_out) / (self.gear * self.eta * self.KT) + self.I_NOLOAD
        return float(min(i, self.I_PEAK))

    def step(self, tau_out: float, dt: float) -> None:
        self.torque += min(1.0, dt / self.TAU_FILT) * (abs(tau_out) - self.torque)
        self.current = self.current_from_torque(self.torque)
        p = self.current ** 2 * self.R_TERM
        self.temp += dt * (p * self.R_TH - (self.temp - self.T_AMB)) / self.TAU_TH



# Spec alias used by STP tools; keep MaxonECi52 name for existing call sites.
class MaxonECi52Model(MaxonECi52):
    """Maxon EC-i 52 current-from-torque + 1st-order lumped thermal ODE."""


def predict_trajectory_kinematic(
    pos: np.ndarray,
    yaw: float,
    v_seq: np.ndarray,
    w_seq: np.ndarray,
    corridor_half_width: float,
    dt: float = TRAJ_DT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Phase 1 unicycle rollout (pure-NumPy fallback) under a command schedule.

    Returns (centerline[N,3], yaws[N], half_widths[N]).

    Integration hook (see SCHEMA.md):
        # out = predictor.predict(telemetry_window, horizon_s=horizon_s)
        # centerline = out["pred_pose"][:, :3]; widths = out["uncertainty_radius"]
    """
    n = len(v_seq)
    center = np.zeros((n, 3))
    yaws = np.zeros(n)
    widths = np.zeros(n)
    x, y, z = float(pos[0]), float(pos[1]), float(pos[2])
    th = yaw
    for k in range(n):
        x += v_seq[k] * math.cos(th) * dt
        y += v_seq[k] * math.sin(th) * dt
        th += w_seq[k] * dt
        center[k] = (x, y, z)
        yaws[k] = th
        widths[k] = corridor_half_width * (1.0 + 0.06 * k * dt)
    return center, yaws, widths


def predict_trailer_kinematic(
    pos: np.ndarray,
    yaw: float,
    psi: float,
    v_seq: np.ndarray,
    w_seq: np.ndarray,
    dt: float = TRAJ_DT,
    M: float = -HITCH_X,
    L_hitch: float = TRAILER_L,
) -> Dict[str, np.ndarray]:
    """
    Articulated tractor-trailer (off-axle hitch) kinematic rollout.

        theta1_dot = (-v sin(psi) - M w cos(psi)) / L_hitch
        psi        = theta1 - theta0       (= hitch_angle, trailer rel. rover)

    Returns rover xy/yaw, trailer (axle-center) xy/yaw and psi arrays [N].
    """
    n = len(v_seq)
    out = {
        "rover_xy": np.zeros((n, 2)),
        "rover_yaw": np.zeros(n),
        "trailer_xy": np.zeros((n, 2)),
        "trailer_yaw": np.zeros(n),
        "psi": np.zeros(n),
    }
    x, y, th0 = float(pos[0]), float(pos[1]), yaw
    th1 = yaw + psi
    sub = 4
    h = dt / sub
    for k in range(n):
        v, w = float(v_seq[k]), float(w_seq[k])
        for _ in range(sub):
            ps = th1 - th0
            th1_dot = (-v * math.sin(ps) - M * w * math.cos(ps)) / L_hitch
            x += v * math.cos(th0) * h
            y += v * math.sin(th0) * h
            th0 += w * h
            th1 += th1_dot * h
            ps = float(np.clip(wrap_pi(th1 - th0), -HITCH_LIMIT, HITCH_LIMIT))
            th1 = th0 + ps
        hx = x - M * math.cos(th0)
        hy = y - M * math.sin(th0)
        out["rover_xy"][k] = (x, y)
        out["rover_yaw"][k] = th0
        out["trailer_xy"][k] = (hx - L_hitch * math.cos(th1), hy - L_hitch * math.sin(th1))
        out["trailer_yaw"][k] = th1
        out["psi"][k] = th1 - th0
    return out


def predict_pendulum_linear(
    theta: np.ndarray, theta_dot: np.ndarray, L_eff: float, taus: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Phase 1 linearized, stationary-pivot lunar pendulum (kept as the ablation
    baseline for AJ's PINN benchmark):  theta(t) = th0 cos(wn t) + thd0/wn sin(wn t),
    wn = sqrt(1.62 / L).  Returns (theta[N, 2], omega_n).
    """
    wn = math.sqrt(G_LUNAR / max(L_eff, 0.5))
    c = np.cos(wn * taus)[:, None]
    s = np.sin(wn * taus)[:, None]
    return theta[None, :] * c + (theta_dot[None, :] / wn) * s, wn


def predict_pendulum(
    r0: Sequence[float],
    v0: Sequence[float],
    L0: float,
    L_dot: float,
    pivots: np.ndarray,
    dt: float = TRAJ_DT,
    L_range: Tuple[float, float] = (0.3, 8.0),
) -> Dict[str, np.ndarray]:
    """
    Moving-pivot nonlinear spherical pendulum (RK4) - AJ's analytical PINN baseline.

    State: bob position relative to the boom tip ``r`` (|r| = L(t)) and its
    relative velocity ``v``. With pivot acceleration a_p(t) from slew / luff and
    a winch rate L_dot (Coriolis / radial term), the rope constraint gives

        r_dd   = g - a_p + lam * r                      (lam <= 0: pull-only rope)
        lam    = (L L_dd + L_dot^2 - |v|^2 - r . (g - a_p)) / L^2,   L_dd = 0

    integrated with classic RK4 + constraint projection (|r| = L, r.v = L L_dot).

    ``pivots``: boom-tip positions on a half-step grid, shape (2N + 1, 3),
    tau_j = j * dt / 2.  Returns dict with ``r`` (N, 3), ``bob`` (N, 3),
    ``sway`` (N, 2) projected angles (atan2(rx, -rz), atan2(ry, -rz)), ``L`` (N,).
    """
    tips = np.asarray(pivots, dtype=np.float64)
    m = len(tips)
    n = (m - 1) // 2
    h = 0.5 * dt
    acc = np.zeros_like(tips)
    if m >= 3:
        acc[1:-1] = (tips[2:] - 2.0 * tips[1:-1] + tips[:-2]) / (h * h)
        acc[0], acc[-1] = acc[1], acc[-2]
    ax, ay, az = acc[:, 0].tolist(), acc[:, 1].tolist(), acc[:, 2].tolist()
    gz = -G_LUNAR
    lo, hi = L_range

    def f(rx, ry, rz, vx, vy, vz, j, L, Ld):
        gx_, gy_, gz_ = -ax[j], -ay[j], gz - az[j]        # g - a_p
        lam = (Ld * Ld - (vx * vx + vy * vy + vz * vz) - (rx * gx_ + ry * gy_ + rz * gz_)) / (L * L)
        if lam > 0.0:
            lam = 0.0
        return vx, vy, vz, gx_ + lam * rx, gy_ + lam * ry, gz_ + lam * rz

    rx, ry, rz = (float(c) for c in r0)
    vx, vy, vz = (float(c) for c in v0)
    out_r = np.zeros((n, 3))
    out_L = np.zeros(n)
    L = float(np.clip(L0, lo, hi))
    for k in range(n):
        Ld = L_dot if lo < L + L_dot * dt < hi else 0.0
        Lm, L1 = L + 0.5 * Ld * dt, L + Ld * dt
        j0, j1, j2 = 2 * k, 2 * k + 1, 2 * k + 2
        k1 = f(rx, ry, rz, vx, vy, vz, j0, L, Ld)
        k2 = f(rx + h * k1[0], ry + h * k1[1], rz + h * k1[2],
               vx + h * k1[3], vy + h * k1[4], vz + h * k1[5], j1, Lm, Ld)
        k3 = f(rx + h * k2[0], ry + h * k2[1], rz + h * k2[2],
               vx + h * k2[3], vy + h * k2[4], vz + h * k2[5], j1, Lm, Ld)
        k4 = f(rx + dt * k3[0], ry + dt * k3[1], rz + dt * k3[2],
               vx + dt * k3[3], vy + dt * k3[4], vz + dt * k3[5], j2, L1, Ld)
        s6 = dt / 6.0
        rx += s6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        ry += s6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        rz += s6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        vx += s6 * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
        vy += s6 * (k1[4] + 2 * k2[4] + 2 * k3[4] + k4[4])
        vz += s6 * (k1[5] + 2 * k2[5] + 2 * k3[5] + k4[5])
        L = L1
        # Constraint projection: |r| = L and radial velocity = L_dot.
        nr = math.sqrt(rx * rx + ry * ry + rz * rz) or 1e-9
        sc = L / nr
        rx, ry, rz = rx * sc, ry * sc, rz * sc
        vr = (vx * rx + vy * ry + vz * rz) / (L * L) - Ld / L
        vx, vy, vz = vx - vr * rx, vy - vr * ry, vz - vr * rz
        out_r[k] = (rx, ry, rz)
        out_L[k] = L
    dz = np.minimum(out_r[:, 2], -1e-6)
    sway = np.column_stack([np.arctan2(out_r[:, 0], -dz), np.arctan2(out_r[:, 1], -dz)])
    return {"r": out_r, "bob": tips[2::2][:n] + out_r, "sway": sway, "L": out_L}


def predict_docking_alignment(
    tp: Dict[str, np.ndarray],
    v_cmd: float,
    berms: Sequence[Tuple[float, float, float, float]],
    k_commit: int = 10_000,
) -> Dict[str, float]:
    """
    Project the articulated rollout onto the habitat docking gate (x = TA_DOCK_FACE_X).

    Returns predicted arrival lateral / yaw error at the gate (``pred_lat_err``,
    ``pred_yaw_err``), whether the gate is reached within the horizon, and a
    status: 0 green (within |lat| < 0.35 m, |yaw| < 8 deg), 1 amber (correction
    needed), 2 red (jackknife |psi| > 35 deg or berm / habitat-wall collision).
    """
    xy, yaw, psi = tp["trailer_xy"], tp["trailer_yaw"], tp["psi"]
    hx = xy[:, 0] - TRAILER_HATCH_OFF * np.cos(yaw)
    hy = xy[:, 1] - TRAILER_HATCH_OFF * np.sin(yaw)
    gate = TA_DOCK_FACE_X
    reached = False
    k_hit = len(hx) - 1
    lat, yerr = float(hy[-1] - TA_DOCK_Y), float(wrap_pi(yaw[-1]))
    cross = np.nonzero(hx <= gate + 0.06)[0]
    if len(cross):
        k_hit = int(cross[0])
        reached = True
        lat, yerr = float(hy[k_hit] - TA_DOCK_Y), float(wrap_pi(yaw[k_hit]))
    elif v_cmd < -0.02 and math.cos(yaw[-1]) > 0.3:
        s = (hx[-1] - gate) / math.cos(yaw[-1])  # straight-line extrapolation
        lat = float(hy[-1] - s * math.sin(yaw[-1]) - TA_DOCK_Y)
    # Jackknife risk over the already-committed window (t -> t + latency).
    k_j = max(0, min(k_hit, k_commit))
    psi_max = float(np.max(np.abs(psi[: k_j + 1]))) if len(psi) else 0.0
    collide = False
    for k in range(0, k_hit + 1, 3):
        for (x0, y0, x1, y1) in berms:
            if float(_segment_distance(np.array(xy[k, 0]), np.array(xy[k, 1]), x0, y0, x1, y1)) < TRAILER_HALF_W + 0.25:
                collide = True
                break
    if reached and abs(lat) > 0.60:  # module would strike the habitat wall / collar
        collide = True
    ok = abs(lat) < DOCK_LAT_TOL and abs(math.degrees(yerr)) < DOCK_YAW_TOL_DEG
    if collide or math.degrees(psi_max) > HITCH_GAUGE_RED:
        status = 2.0
    elif ok:
        status = 0.0
    else:
        status = 1.0
    return {
        "pred_lat_err": lat, "pred_yaw_err": yerr, "reached": float(reached),
        "k_hit": float(k_hit), "status": status, "psi_max": psi_max,
        "hatch_xy": np.column_stack([hx, hy]),
    }


def random_waypoint(rng: np.random.Generator, margin: float = 6.0) -> np.ndarray:
    return np.array(
        [
            rng.uniform(-TERRAIN_HALF_X + margin, TERRAIN_HALF_X - margin),
            rng.uniform(-TERRAIN_HALF_Y + margin, TERRAIN_HALF_Y - margin),
            0.0,
        ],
        dtype=np.float64,
    )



class ArticulatedTrailerKinematics:
    """Off-axle hitch kinematic rollout (Scenario A)."""

    def __init__(self, M: float = -HITCH_X, L_hitch: float = TRAILER_L):
        self.M = M
        self.L_hitch = L_hitch

    def predict(
        self,
        pos: np.ndarray,
        yaw: float,
        psi: float,
        v_seq: np.ndarray,
        w_seq: np.ndarray,
        dt: float = TRAJ_DT,
    ) -> Dict[str, np.ndarray]:
        return predict_trailer_kinematic(pos, yaw, psi, v_seq, w_seq, dt, self.M, self.L_hitch)


class SphericalPendulumPredictor:
    """Moving-pivot nonlinear spherical pendulum (RK4) - AJ's PINN baseline."""

    def predict(
        self,
        r0: Sequence[float],
        v0: Sequence[float],
        L0: float,
        L_dot: float,
        pivots: np.ndarray,
        dt: float = TRAJ_DT,
        L_range: Tuple[float, float] = (0.3, 8.0),
    ) -> Dict[str, np.ndarray]:
        return predict_pendulum(r0, v0, L0, L_dot, pivots, dt, L_range)

    def predict_linear(
        self, theta: np.ndarray, theta_dot: np.ndarray, L_eff: float, taus: np.ndarray
    ):
        return predict_pendulum_linear(theta, theta_dot, L_eff, taus)


class Forecaster:
    """
    Thin wrapper around the optional `forecasting.VISORPredictor`.

    Returns None (-> analytical fallback) when PyTorch / weights are missing or
    any inference call fails, so visor.py always runs on mujoco + numpy only.
    """

    def __init__(self, checkpoint: Optional[str]):
        self.predictor = None
        self.note = "analytical NumPy fallback"
        if VISORPredictor is not None and checkpoint:
            try:
                self.predictor = VISORPredictor(checkpoint, device="auto")
                self.note = f"VISORPredictor ({checkpoint})"
            except Exception as exc:  # pragma: no cover
                self.note = f"analytical fallback (predictor init failed: {exc})"

    def rover_path(self, window: np.ndarray, horizon_s: float) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if self.predictor is None or window.shape[0] < WINDOW_STEPS:
            return None
        try:
            out = self.predictor.predict(window, horizon_s=horizon_s)
            return np.asarray(out["pred_pose"])[:, :3], np.asarray(out["uncertainty_radius"])
        except Exception:  # pragma: no cover
            self.predictor = None
            self.note = "analytical fallback (predict() failed)"
            return None
