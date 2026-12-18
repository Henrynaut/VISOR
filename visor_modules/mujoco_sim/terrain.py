"""
Procedural lunar south-pole heightfield, matte regolith albedo, and TerrainMap.

MuJoCo scene builders consume these arrays; this module itself stays NumPy-only
so heightfield generation can be reused without opening a GL context.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence, Tuple, Union

import numpy as np

from visor_modules.bridges.stp_bridge import DemMetadata, SceneManifest, sha256_file
from visor_modules.config import (
    HFIELD_NCOL,
    HFIELD_NROW,
    HFIELD_PEAK,
    PAD_CENTER,
    PAD_HALF,
    REGOLITH_TEX_RES,
    TERRAIN_HALF_X,
    TERRAIN_HALF_Y,
)
from visor_modules.dynamics import _segment_distance

def generate_heightfield(nrow: int, ncol: int, rng: np.random.Generator) -> np.ndarray:
    """
    Procedural lunar south-pole regolith elevation map normalized to [0, 1]
    (wander arena; unchanged from the Phase 1 sandbox).

    Layers (in normalized map coords x,y in [-1, 1]):
      1. Rolling hills / ridges - multi-frequency sinusoids.
      2. Impact craters - Gaussian bowls with raised ejecta rims.
      3. Regolith berms - linear protective mounds around the landing pad.
      4. Fine-scale noise - micro-roughness for wheel contact variety.
    """
    y = np.linspace(-1.0, 1.0, nrow)
    x = np.linspace(-1.0, 1.0, ncol)
    xx, yy = np.meshgrid(x, y)

    h = 0.22 * np.sin(1.8 * xx) * np.cos(1.4 * yy)
    h += 0.14 * np.sin(3.4 * xx + 0.6) * np.sin(2.8 * yy - 0.3)
    h += 0.08 * np.sin(6.2 * xx) * np.cos(5.5 * yy)
    h += 0.05 * np.sin(2.1 * (xx + yy)) * np.cos(1.7 * (xx - yy))

    for _ in range(28):
        cx, cy = rng.uniform(-0.92, 0.92, size=2)
        radius = rng.uniform(0.04, 0.18)
        dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        bowl = -np.exp(-((dist / radius) ** 2))
        rim = 0.40 * np.exp(-(((dist - radius * 0.88) / (radius * 0.22)) ** 2))
        h += (0.18 + 0.12 * rng.random()) * (bowl + rim)

    pad_nx = PAD_CENTER[0] / TERRAIN_HALF_X
    pad_ny = PAD_CENTER[1] / TERRAIN_HALF_Y
    pad_hx = PAD_HALF / TERRAIN_HALF_X
    pad_hy = PAD_HALF / TERRAIN_HALF_Y
    berm_half = 0.035

    def _berm_segment(x0, y0, x1, y1, width):
        nonlocal h
        vx, vy = x1 - x0, y1 - y0
        seg_len2 = vx * vx + vy * vy + 1e-12
        t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / seg_len2, 0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        d = np.sqrt((xx - px) ** 2 + (yy - py) ** 2)
        h += 0.28 * np.exp(-((d / width) ** 2))

    x_l, x_r = pad_nx - pad_hx, pad_nx + pad_hx
    y_b, y_t = pad_ny - pad_hy, pad_ny + pad_hy
    _berm_segment(x_l, y_b, x_r, y_b, berm_half)
    _berm_segment(x_l, y_t, x_r, y_t, berm_half)
    _berm_segment(x_l, y_b, x_l, y_t, berm_half)
    _berm_segment(x_r, y_b, x_r, y_b + 0.55 * (y_t - y_b), berm_half)

    theta = np.linspace(-0.6, 1.8, 40)
    br = pad_hx + 0.08
    for i in range(len(theta) - 1):
        _berm_segment(
            pad_nx + br * np.cos(theta[i]),
            pad_ny + br * np.sin(theta[i]),
            pad_nx + br * np.cos(theta[i + 1]),
            pad_ny + br * np.sin(theta[i + 1]),
            berm_half * 0.7,
        )

    # Micro-roughness, low-passed so adjacent cells never form jagged facets.
    h += 0.02 * _normalized(gaussian_blur(rng.standard_normal((nrow, ncol)), 1.2))
    h = gaussian_blur(h, 0.8)
    h = (h - h.min()) / (np.ptp(h) + 1e-8)
    return h.astype(np.float32)


def _gauss_kernel(sigma: float) -> np.ndarray:
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / max(sigma, 1e-6)) ** 2)
    return k / k.sum()


def gaussian_blur(a: np.ndarray, sigma: float, wrap: bool = False) -> np.ndarray:
    """Separable Gaussian blur in pure NumPy (edge-clamped or periodic)."""
    if sigma <= 0:
        return np.asarray(a, dtype=np.float64)
    k = _gauss_kernel(sigma)
    r = len(k) // 2
    out = np.asarray(a, dtype=np.float64)
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (r, r)
        p = np.pad(out, pad, mode="wrap" if wrap else "edge")
        acc = np.zeros_like(out)
        n = out.shape[axis]
        for i, w in enumerate(k):
            sl = [slice(None), slice(None)]
            sl[axis] = slice(i, i + n)
            acc += w * p[tuple(sl)]
        out = acc
    return out


def _normalized(a: np.ndarray) -> np.ndarray:
    return (a - a.mean()) / (a.std() + 1e-9)


def _spectral_noise(rng: np.random.Generator, n: int, beta: float, kmin: float = 1.0) -> np.ndarray:
    """Seamless 1/f^beta fractal noise (multi-octave fBm) via inverse FFT, unit std."""
    fy = np.fft.fftfreq(n)[:, None] * n
    fx = np.fft.rfftfreq(n)[None, :] * n
    f = np.sqrt(fx * fx + fy * fy)
    amp = np.where(f >= kmin, 1.0 / np.maximum(f, 1e-6) ** (beta * 0.5), 0.0).astype(np.float32)
    spec = amp * (rng.standard_normal(amp.shape, dtype=np.float32)
                  + 1j * rng.standard_normal(amp.shape, dtype=np.float32))
    out = np.fft.irfft2(spec, s=(n, n)).astype(np.float32)
    return _normalized(out).astype(np.float32)


def generate_regolith_texture(elev01: np.ndarray, seed: int, res: int = REGOLITH_TEX_RES) -> np.ndarray:
    """
    Procedural lunar south-pole regolith albedo (uint8 RGB, res x res) in pure
    NumPy, draped 1:1 over the heightfield (texrepeat 1 1).

    Layers: dusty basalt-grey base, multi-octave fBm albedo mottling, crater rim /
    ejecta brightening and floor darkening from the heightfield curvature, fresh
    slope exposure, sub-grid craterlets, and fine-grain micro-speckle.
    Row 0 of the returned image maps to +Y (MuJoCo hfield texture convention).
    """
    rng = np.random.default_rng(seed + 7919)
    n = int(res)
    # Upsample elevation (meters) to texture resolution (bilinear).
    e = np.asarray(elev01, dtype=np.float32) * HFIELD_PEAK
    nr, nc = e.shape
    ys = np.linspace(0, nr - 1, n, dtype=np.float32)
    xs = np.linspace(0, nc - 1, n, dtype=np.float32)
    i0 = np.clip(ys.astype(np.int32), 0, nr - 2)
    j0 = np.clip(xs.astype(np.int32), 0, nc - 2)
    ty = (ys - i0)[:, None]
    tx = (xs - j0)[None, :]
    E = (e[i0][:, j0] * (1 - ty) * (1 - tx) + e[i0 + 1][:, j0] * ty * (1 - tx)
         + e[i0][:, j0 + 1] * (1 - ty) * tx + e[i0 + 1][:, j0 + 1] * ty * tx)
    cell = 2.0 * TERRAIN_HALF_X / (n - 1)
    gy, gx = np.gradient(E, cell)
    slope = np.sqrt(gx * gx + gy * gy)
    # Curvature at ~1.5 m scale: rims (convex) brighten, bowls darken.
    Es = gaussian_blur(E, 1.5 / cell).astype(np.float32)
    lap = (np.roll(Es, 1, 0) + np.roll(Es, -1, 0) + np.roll(Es, 1, 1) + np.roll(Es, -1, 1) - 4 * Es) / (cell * cell)
    curv = np.clip(-lap / 0.6, -1.0, 1.0)

    alb = 0.54 + 0.055 * _spectral_noise(rng, n, 3.2, kmin=2.0)     # large mottling
    alb += 0.030 * _spectral_noise(rng, n, 2.0, kmin=24.0)         # mid-scale grain
    alb += 0.050 * curv + 0.10 * np.clip(slope / 0.6, 0.0, 1.0)    # rims / fresh slopes
    # Sub-grid craterlets (0.3 - 2.5 m): dark floors with bright ejecta halos.
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    for _ in range(260):
        cx, cy = rng.uniform(0, n, size=2)
        r = float(np.exp(rng.uniform(np.log(0.3), np.log(2.5)))) / cell
        x0, x1 = int(max(0, cx - 3 * r)), int(min(n, cx + 3 * r + 1))
        y0, y1 = int(max(0, cy - 3 * r)), int(min(n, cy + 3 * r + 1))
        if x1 <= x0 or y1 <= y0:
            continue
        d = np.hypot(xx[y0:y1, x0:x1] - cx, yy[y0:y1, x0:x1] - cy) / r
        alb[y0:y1, x0:x1] += (-0.07 * np.exp(-(d / 0.7) ** 2)
                              + 0.06 * np.exp(-((d - 1.05) / 0.25) ** 2)
                              + 0.02 * np.exp(-((d - 1.6) / 0.6) ** 2))
    del yy, xx
    alb += 0.035 * rng.standard_normal((n, n), dtype=np.float32)    # micro-speckle
    grains = rng.random((n, n), dtype=np.float32)
    alb += np.where(grains > 0.997, 0.16, 0.0) - np.where(grains < 0.003, 0.10, 0.0)
    alb = np.clip(alb, 0.18, 0.95)
    # Dusty basalt grey with a faint warm (highland) / cool (mare) tint drift.
    tint = 0.5 + 0.5 * np.tanh(_spectral_noise(rng, n, 3.6, kmin=1.5))
    base = np.stack([0.60 + 0.03 * tint, 0.585 + 0.015 * tint, 0.56 - 0.01 * tint], axis=-1)
    rgb = np.clip(alb[..., None] * base * 1.05, 0.0, 1.0)
    return np.flipud((rgb * 255.0 + 0.5).astype(np.uint8))


def generate_worksite_heightfield(
    nrow: int,
    ncol: int,
    rng: np.random.Generator,
    flat_rects: Sequence[Tuple[float, float, float, float, float]],
    berms: Sequence[Tuple[float, float, float, float]],
    base: float,
    berm_height: float = 0.50,
    berm_sigma: float = 0.80,
) -> np.ndarray:
    """
    Scenario A/B work-site terrain in world meters, normalized to [0, 1].

    Gentle rolling regolith + craters kept away from the work zone, a leveled
    (flattened) pad at ``base`` meters, and Gaussian regolith berms along the
    given segments (x0, y0, x1, y1).
    """
    xs = np.linspace(-TERRAIN_HALF_X, TERRAIN_HALF_X, ncol)
    ys = np.linspace(-TERRAIN_HALF_Y, TERRAIN_HALF_Y, nrow)
    X, Y = np.meshgrid(xs, ys)
    h = base + 0.22 * np.sin(X / 9.0 + 0.4) * np.cos(Y / 11.0)
    h += 0.12 * np.sin(X / 4.3) * np.sin(Y / 5.1 + 0.7)
    h += 0.05 * np.sin((X + Y) / 2.2)

    placed = 0
    attempts = 0
    while placed < 14 and attempts < 200:
        attempts += 1
        cx = rng.uniform(-TERRAIN_HALF_X + 6, TERRAIN_HALF_X - 6)
        cy = rng.uniform(-TERRAIN_HALF_Y + 6, TERRAIN_HALF_Y - 6)
        r = rng.uniform(2.0, 6.0)
        clear = True
        for (rx, ry, hx, hy, _blend) in flat_rects:
            if abs(cx - rx) < hx + r + 6.0 and abs(cy - ry) < hy + r + 6.0:
                clear = False
        if not clear:
            continue
        d = np.hypot(X - cx, Y - cy)
        depth = rng.uniform(0.35, 0.65)
        h += depth * (-np.exp(-((d / r) ** 2)) + 0.4 * np.exp(-(((d - 0.9 * r) / (0.25 * r)) ** 2)))
        placed += 1

    h += 0.03 * _normalized(gaussian_blur(rng.standard_normal((nrow, ncol)), 1.5))

    for (cx, cy, hx, hy, blend) in flat_rects:
        dx = np.maximum(np.abs(X - cx) - hx, 0.0)
        dy = np.maximum(np.abs(Y - cy) - hy, 0.0)
        d = np.hypot(dx, dy)
        w = np.clip(1.0 - d / blend, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        h = h * (1.0 - w) + base * w

    for (x0, y0, x1, y1) in berms:
        d = _segment_distance(X, Y, x0, y0, x1, y1)
        h += berm_height * np.exp(-((d / berm_sigma) ** 2))

    # Light final low-pass: keeps the leveled pad exact (constant stays constant)
    # while rounding the pad-pit / berm shoulders into smooth regolith slopes.
    h = gaussian_blur(h, 0.9)
    return np.clip(h / HFIELD_PEAK, 0.0, 1.0).astype(np.float32)


def generate_colony_heightfield(
    nrow: int,
    ncol: int,
    rng: np.random.Generator,
    base: float,
    flat_rects: Sequence[Tuple[float, float, float, float, float]],
    berms: Sequence[Tuple[float, float, float, float]],
    craters: Sequence[Tuple[float, float, float, float, float, float]],
    berm_height: float = 0.50,
    berm_sigma: float = 0.80,
) -> np.ndarray:
    """
    Scenario C established-colony terrain (world meters -> normalized [0, 1]).

    Rolling south-pole regolith with random far-field craters, leveled (graded) colony
    plains at ``base`` (``flat_rects``: cx, cy, hx, hy, blend), explicit craters applied
    *after* grading (``craters``: cx, cy, rim_radius, bowl_depth, rim_height, rim_sigma; the
    elevated overwatch rim / ISRU crater), and static Gaussian berms (landing-pad horseshoe,
    reactor shield) with the same height / sigma the STP manifest exports.
    """
    xs = np.linspace(-TERRAIN_HALF_X, TERRAIN_HALF_X, ncol)
    ys = np.linspace(-TERRAIN_HALF_Y, TERRAIN_HALF_Y, nrow)
    X, Y = np.meshgrid(xs, ys)
    h = base + 0.26 * np.sin(X / 9.5 + 0.9) * np.cos(Y / 12.0 - 0.3)
    h += 0.14 * np.sin(X / 4.6 + 0.2) * np.sin(Y / 5.3 + 1.1)
    h += 0.05 * np.sin((X - Y) / 2.4)

    placed = attempts = 0
    while placed < 18 and attempts < 400:
        attempts += 1
        cx = rng.uniform(-TERRAIN_HALF_X + 5, TERRAIN_HALF_X - 5)
        cy = rng.uniform(-TERRAIN_HALF_Y + 5, TERRAIN_HALF_Y - 5)
        r = rng.uniform(2.0, 7.0)
        if any(abs(cx - rx) < hx + r + 5.0 and abs(cy - ry) < hy + r + 5.0 for (rx, ry, hx, hy, _b) in flat_rects):
            continue
        d = np.hypot(X - cx, Y - cy)
        depth = rng.uniform(0.35, 0.75)
        h += depth * (-np.exp(-((d / r) ** 2)) + 0.4 * np.exp(-(((d - 0.9 * r) / (0.25 * r)) ** 2)))
        placed += 1
    h += 0.03 * _normalized(gaussian_blur(rng.standard_normal((nrow, ncol)), 1.5))

    for (cx, cy, hx, hy, blend) in flat_rects:
        dx = np.maximum(np.abs(X - cx) - hx, 0.0)
        dy = np.maximum(np.abs(Y - cy) - hy, 0.0)
        w = np.clip(1.0 - np.hypot(dx, dy) / blend, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        h = h * (1.0 - w) + base * w

    for (cx, cy, R, depth, rim_h, rim_s) in craters:
        d = np.hypot(X - cx, Y - cy)
        h += -depth * np.exp(-((d / (0.72 * R)) ** 2)) + rim_h * np.exp(-(((d - R) / rim_s) ** 2))

    for (x0, y0, x1, y1) in berms:
        d = _segment_distance(X, Y, x0, y0, x1, y1)
        h += berm_height * np.exp(-((d / berm_sigma) ** 2))

    h = gaussian_blur(h, 0.9)
    return np.clip(h / HFIELD_PEAK, 0.0, 1.0).astype(np.float32)


def habitat_berm_window(
    nrow: int,
    ncol: int,
    center: Tuple[float, float],
    r_crest: float,
    sigma: float,
    arc_deg: Tuple[float, float],
    lanes_deg: Sequence[float],
) -> Tuple[slice, slice, np.ndarray, np.ndarray]:
    """
    Grid window + per-lane basis for the Scenario C protective berm around Habitat B.

    Returns ``(rows, cols, radial[h, w], lane_w[k, h, w])``: ``radial`` is the unit crest profile
    ``exp(-((d - r_crest) / sigma)^2)`` and ``lane_w`` an angular partition of unity over the arc so
    ``height = H * radial * clip(sum_k fill_k * lane_w[k], 0, 1)`` rises lane by lane as rocks arrive.
    """
    cx, cy = center
    reach = r_crest + 3.0 * sigma
    j0 = int(max(0, math.floor((cx - reach + TERRAIN_HALF_X) / (2 * TERRAIN_HALF_X) * (ncol - 1))))
    j1 = int(min(ncol, math.ceil((cx + reach + TERRAIN_HALF_X) / (2 * TERRAIN_HALF_X) * (ncol - 1)) + 1))
    i0 = int(max(0, math.floor((cy - reach + TERRAIN_HALF_Y) / (2 * TERRAIN_HALF_Y) * (nrow - 1))))
    i1 = int(min(nrow, math.ceil((cy + reach + TERRAIN_HALF_Y) / (2 * TERRAIN_HALF_Y) * (nrow - 1)) + 1))
    xs = -TERRAIN_HALF_X + np.arange(j0, j1) * (2 * TERRAIN_HALF_X) / (ncol - 1)
    ys = -TERRAIN_HALF_Y + np.arange(i0, i1) * (2 * TERRAIN_HALF_Y) / (nrow - 1)
    X, Y = np.meshgrid(xs, ys)
    d = np.hypot(X - cx, Y - cy)
    radial = np.exp(-(((d - r_crest) / sigma) ** 2))
    th = np.degrees(np.arctan2(Y - cy, X - cx))
    lanes = list(lanes_deg)
    lane_w = np.zeros((len(lanes),) + X.shape)
    lo, hi = arc_deg
    taper = 7.0
    for k, a in enumerate(lanes):
        left = lanes[k - 1] if k > 0 else None
        right = lanes[k + 1] if k + 1 < len(lanes) else None
        w = np.zeros_like(th)
        if left is None:   # plateau to the arc start, then taper
            w = np.where(th <= a, np.clip((th - (lo - taper)) / taper, 0.0, 1.0), w)
        else:
            w = np.where(th <= a, np.clip((th - left) / (a - left), 0.0, 1.0), w)
        if right is None:
            w = np.where(th > a, np.clip(((hi + taper) - th) / taper, 0.0, 1.0), w)
        else:
            w = np.where(th > a, np.clip((right - th) / (right - a), 0.0, 1.0), w)
        lane_w[k] = w
    return slice(i0, i1), slice(j0, j1), radial, lane_w


class TerrainMap:
    """Bilinear sampler of the MuJoCo heightfield (world meters)."""

    def __init__(self, elev01: np.ndarray):
        self.e = np.asarray(elev01, dtype=np.float64)
        self.nrow, self.ncol = self.e.shape

    def height(self, x: float, y: float) -> float:
        fx = (x + TERRAIN_HALF_X) / (2 * TERRAIN_HALF_X) * (self.ncol - 1)
        fy = (y + TERRAIN_HALF_Y) / (2 * TERRAIN_HALF_Y) * (self.nrow - 1)
        fx = float(np.clip(fx, 0.0, self.ncol - 1.000001))
        fy = float(np.clip(fy, 0.0, self.nrow - 1.000001))
        j, i = int(fx), int(fy)
        tx, ty = fx - j, fy - i
        e = self.e
        v = (
            e[i, j] * (1 - tx) * (1 - ty)
            + e[i, j + 1] * tx * (1 - ty)
            + e[i + 1, j] * (1 - tx) * ty
            + e[i + 1, j + 1] * tx * ty
        )
        return float(v * HFIELD_PEAK)

    def max_height(self, x: float, y: float, rx: float, ry: float) -> float:
        return max(
            self.height(x + dx, y + dy)
            for dx in (-rx, 0.0, rx)
            for dy in (-ry, 0.0, ry)
        )

    def slope(self, x: float, y: float, yaw: float) -> Tuple[float, float]:
        """(terrain_pitch, terrain_roll) in the body ZYX convention."""
        d = 0.35
        dzdx = (self.height(x + d, y) - self.height(x - d, y)) / (2 * d)
        dzdy = (self.height(x, y + d) - self.height(x, y - d)) / (2 * d)
        c, s = math.cos(yaw), math.sin(yaw)
        along = dzdx * c + dzdy * s
        lateral = -dzdx * s + dzdy * c
        # Nose-up = negative pitch in ZYX; left-side-up = positive roll.
        return -math.atan(along), math.atan(lateral)



# ---------------------------------------------------------------------------
# Shared DEM (MuJoCo <-> Space Teams PRO)
# ---------------------------------------------------------------------------

def export_dem_npy(elev01: np.ndarray, out_dir: Union[str, Path], scenario: str,
                   datum_alt_m: float = 0.0) -> DemMetadata:
    """
    Write the active heightfield as ``<out_dir>/<scenario>_dem.npy`` (float32, **meters** above z = 0).

    ``elev01`` is the normalized MuJoCo ``<hfield>`` array in [0, 1]; meters = ``elev01 * HFIELD_PEAK``
    over the full ``2*TERRAIN_HALF_X x 2*TERRAIN_HALF_Y`` extent. Returns the manifest ``dem`` block
    (with the file's SHA-256).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dem_m = (np.asarray(elev01, dtype=np.float64) * HFIELD_PEAK).astype(np.float32)
    path = out_dir / f"{scenario}_dem.npy"
    np.save(path, dem_m, allow_pickle=False)
    return DemMetadata(
        file=path.name, dtype="float32", rows=int(dem_m.shape[0]), cols=int(dem_m.shape[1]),
        size_xy_m=[2.0 * TERRAIN_HALF_X, 2.0 * TERRAIN_HALF_Y], origin_xyz_m=[0.0, 0.0, 0.0],
        datum_alt_m=float(datum_alt_m), sha256=sha256_file(path),
    )


def _resample_bilinear(a: np.ndarray, nrow: int, ncol: int) -> np.ndarray:
    """Corner-aligned bilinear resize (same grid convention as ``TerrainMap``)."""
    nr, nc = a.shape
    if (nr, nc) == (nrow, ncol):
        return a
    fy = np.linspace(0.0, nr - 1, nrow)
    fx = np.linspace(0.0, nc - 1, ncol)
    i0 = np.clip(fy.astype(np.int64), 0, nr - 2)
    j0 = np.clip(fx.astype(np.int64), 0, nc - 2)
    ty = (fy - i0)[:, None]
    tx = (fx - j0)[None, :]
    return (a[i0][:, j0] * (1 - ty) * (1 - tx) + a[i0 + 1][:, j0] * ty * (1 - tx)
            + a[i0][:, j0 + 1] * (1 - ty) * tx + a[i0 + 1][:, j0 + 1] * ty * tx)


def load_external_dem(manifest_path: Union[str, Path], verify: bool = True,
                      allow_clip: bool = False) -> np.ndarray:
    """
    Load an STP-exported (or VISOR-exported) heightfield for MuJoCo's ``<hfield>``.

    Reads ``manifest_path`` (``SceneManifest`` JSON), verifies the DEM's SHA-256 / dtype / shape,
    checks the extent equals the arena (``2*TERRAIN_HALF_X x 2*TERRAIN_HALF_Y``) with the DEM centered
    on the world origin, and returns the normalized ``[0, 1]`` ``float32`` array at the model's
    ``HFIELD_NROW x HFIELD_NCOL`` resolution (bilinear resample if the DEM differs), i.e. the exact
    elevation scale ``HFIELD_PEAK`` of the compiled hfield. Heights outside ``[0, HFIELD_PEAK]`` raise
    unless ``allow_clip``. Assign the result to ``model.hfield_data`` (or ``SimSettings.dem_manifest``).
    """
    manifest_path = Path(manifest_path)
    man = SceneManifest.from_json_file(manifest_path)
    dem = man.load_dem(manifest_path.parent, verify=verify).astype(np.float64)
    want = [2.0 * TERRAIN_HALF_X, 2.0 * TERRAIN_HALF_Y]
    if not np.allclose(man.dem.size_xy_m, want, atol=1e-6):
        raise ValueError(f"DEM extent {man.dem.size_xy_m} m != MuJoCo hfield extent {want} m")
    ox, oy, oz = man.dem.origin_xyz_m
    if abs(ox) > 1e-6 or abs(oy) > 1e-6:
        raise ValueError(f"DEM origin xy ({ox}, {oy}) must be (0, 0): the hfield geom sits at the world origin")
    if not np.all(np.isfinite(dem)):
        raise ValueError("DEM contains non-finite heights")
    h = _resample_bilinear(dem + oz, HFIELD_NROW, HFIELD_NCOL)
    lo, hi = float(h.min()), float(h.max())
    if (lo < -1e-4 or hi > HFIELD_PEAK + 1e-4) and not allow_clip:
        raise ValueError(f"DEM height range [{lo:.3f}, {hi:.3f}] m outside the hfield scale [0, {HFIELD_PEAK}] m "
                         f"(pass allow_clip=True to clamp)")
    return np.clip(h / HFIELD_PEAK, 0.0, 1.0).astype(np.float32)
