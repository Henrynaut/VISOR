"""
Headless smoke, offscreen PNG capture, --paper-figures, and --capture-videos.

Videos are 1280x720 @ 20 FPS. Frames are piped as raw RGB24 to ffmpeg when
``shutil.which("ffmpeg")`` finds a binary; otherwise a pure-Python GIF fallback
is used. Every clip also writes a 3-panel storyboard PNG (start / mid /
docking or touchdown).
"""

from __future__ import annotations

import collections
import csv
import math
import struct
import time
import zlib
from dataclasses import dataclass
import shutil
from pathlib import Path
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

from visor_modules.logging_io import parse_schema_columns
from visor_modules.state import OperatorInput, SimSettings
from visor_modules.mujoco_sim.controller import VisorSim
from visor_modules.mujoco_sim.renderer import VisorRenderer

def run_headless_smoke(settings: SimSettings, steps: int, record: bool, log_trial: bool) -> int:
    """Run ``steps`` control frames (20 ms each) without any window."""
    sim = VisorSim(settings)
    g = np.array(sim.model.opt.gravity)
    ok = True
    if not np.allclose(g, LUNAR_GRAVITY):
        print(f"[SMOKE] FAIL gravity {g} != {LUNAR_GRAVITY}")
        ok = False
    if record:
        sim.start_recording()
    if log_trial:
        sim.start_trial()
    stats: Dict[str, List[float]] = collections.defaultdict(list)
    imu_t01 = None
    t_wall = time.time()
    for i in range(steps):
        sim.step_frame(OperatorInput())
        if imu_t01 is None and sim.time >= 0.1 - 1e-9:
            imu_t01 = sim.telemetry_row()["imu_az"]
        stats["overlay_ms"].append(sim.overlay_ms)
        if sim.crane is not None and not sim.overlay["crane"]["resting"]:
            stats["pendulum_ms"].append(sim.pendulum_ms)
        if not (np.all(np.isfinite(sim.data.qpos)) and np.all(np.isfinite(sim.data.qvel))):
            print(f"[SMOKE] FAIL non-finite state at frame {i} (t={sim.time:.3f}s)")
            ok = False
            break
        sel = sim.selected
        stats["speed"].append(sel.speed)
        stats["current"].append(sim.motors[sim.fleet.selected].current)
        stats["temp"].append(sim.motors[sim.fleet.selected].temp)
        stats["qvel_max"].append(float(np.max(np.abs(sim.data.qvel))))
        if sim.trailer is not None:
            stats["docked_t"].append((sim.time, sim.trailer.docked))
            stats["hitch_deg"].append(math.degrees(sim.trailer.psi))
            stats["hitch_pitch_deg"].append(math.degrees(sim.trailer.pitch))
        if sim.crane is not None:
            c = sim.crane
            stats["sway_deg"].append(math.degrees(math.hypot(*c.sway)))
            stats["tension"].append(c.tension)
            stats["cable"].append(c.cable)
            stats["payload_z"].append(c.payload_pos[2])
            stats["hoist_current"].append(c.hoist_motor.current)
            stats["boom_yaw_deg"].append(math.degrees(c.boom_yaw))
            if sim.time > 2.0:
                stats["tension_settled"].append(c.tension)
    wall = time.time() - t_wall
    trial_row = sim.stop_trial() if log_trial else None
    rec_path, rec_rows = (sim.recorder.path, sim.recorder.rows) if sim.recorder else (None, 0)
    sim.stop_recording()

    print("=" * 72)
    print(f"[SMOKE] scenario={sim.scenario} frames={steps} sim_t={sim.time:.2f}s wall={wall:.1f}s "
          f"({sim.time / max(wall, 1e-9):.1f}x realtime)")
    print(f"[SMOKE] gravity={tuple(round(float(v), 3) for v in g)}  finite={'OK' if ok else 'FAIL'}  "
          f"forecaster={sim.forecaster.note}")

    def rng_(name, fmt="{:.3f}"):
        a = np.asarray(stats[name])
        if a.size == 0:
            return "n/a"
        return f"min {fmt.format(a.min())}  max {fmt.format(a.max())}  mean {fmt.format(a.mean())}"

    imu_ok = imu_t01 is not None and abs(imu_t01 - G_LUNAR) < 0.25
    print(f"[SMOKE] imu_az @ t=0.1 s    : {imu_t01 if imu_t01 is not None else float('nan'):.3f} m/s^2 "
          f"(expect ~{G_LUNAR}) {'OK' if imu_ok else 'FAIL'}")
    ok = ok and imu_ok
    print(f"[SMOKE] overlay compute ms  : {rng_('overlay_ms')}")
    print(f"[SMOKE] bridge              : {settings.bridge} -> {type(sim.bridge).__name__} "
          f"{sim.bridge.get_comms_status(sim.time).get('bridge', '')}")
    print(f"[SMOKE] rover speed m/s     : {rng_('speed')}")
    print(f"[SMOKE] |qvel| max          : {max(stats['qvel_max']) if stats['qvel_max'] else 0:.3f}")
    print(f"[SMOKE] drive current A     : {rng_('current')}")
    print(f"[SMOKE] drive temp C        : {rng_('temp')}")
    if sim.trailer is not None:
        h = np.abs(stats["hitch_deg"])
        print(f"[SMOKE] hitch angle deg     : {rng_('hitch_deg', '{:+.2f}')}  max|.| {h.max():.2f}")
        print(f"[SMOKE] hitch pitch deg     : {rng_('hitch_pitch_deg', '{:+.2f}')}")
        tr = sim.trailer
        print(f"[SMOKE] trailer final xy    : ({tr.center[0]:+.2f}, {tr.center[1]:+.2f})")
        print(f"[SMOKE] docking final       : gap {tr.dock_gap:.3f} m  lat {tr.dock_lat:+.3f} m  "
              f"yaw {math.degrees(tr.dock_yaw):+.2f} deg  docked={tr.docked} "
              f"(tol |lat|<{DOCK_LAT_TOL} m, |yaw|<{DOCK_YAW_TOL_DEG} deg)")
        if settings.auto_demo and sim.time >= 17.0:
            first = next((t for t, d in stats["docked_t"] if d), None)
            print(f"[SMOKE] docking reached     : {'t=%.2f s' % first if first is not None else 'NO'}")
            ok = ok and first is not None
    if sim.crane is not None:
        print(f"[SMOKE] sway deg            : {rng_('sway_deg')}")
        print(f"[SMOKE] hoist tension N     : {rng_('tension', '{:.1f}')}")
        print(f"[SMOKE] tension (t>2s) N    : {rng_('tension_settled', '{:.1f}')}  "
              f"(static m*g = {PAYLOAD_MASS * G_LUNAR:.1f})")
        print(f"[SMOKE] cable length m      : {rng_('cable')}")
        print(f"[SMOKE] payload z m         : {rng_('payload_z')}")
        print(f"[SMOKE] hoist current A     : {rng_('hoist_current')}")
        print(f"[SMOKE] boom yaw deg        : {rng_('boom_yaw_deg', '{:+.1f}')}")
        c = sim.crane
        print(f"[SMOKE] pendulum RK4 ms     : {rng_('pendulum_ms')}  (budget < 0.5 ms)")
        print(f"[SMOKE] offload events      : liftoff {c.liftoff_t}  touchdown {c.touchdown_t} "
              f"(vz {c.touchdown_vz:+.3f} m/s, bed-local {np.round(c.touchdown_local, 3).tolist()})  "
              f"release {c.release_t}  max sway {c.max_sway_deg:.1f} deg  on_bed={c.payload_on_bed} "
              f"latched={c.latched}")
        if settings.auto_demo and sim.time >= 18.0:
            seq_ok = (c.liftoff_t is not None and c.touchdown_t is not None and c.release_t is not None
                      and c.liftoff_t < c.touchdown_t < c.release_t and c.payload_on_bed and not c.latched
                      and abs(c.touchdown_local[0]) <= CHOCK_SAFE[0] and abs(c.touchdown_local[1]) <= CHOCK_SAFE[1])
            print(f"[SMOKE] lift->sway->touchdown->release: {'OK' if seq_ok else 'FAIL'}")
            ok = ok and seq_ok
    if sim.colony is not None:
        cs = sim.colony
        print(f"[SMOKE] colony phase        : {cs.phase}/{6}  step='{cs.phase_step}'")
        print(f"[SMOKE] pad clearance m     : {cs.boulder_clear_dist():+.3f}")
        print(f"[SMOKE] berm fill           : {float(np.mean(cs.fill)):.3f}")
        print(f"[SMOKE] Habitat B online    : {cs.mated}")
        print(f"[SMOKE] min SOC / Tmax      : {float(np.min(cs.soc)):.3f} / {max(m.temp for m in cs.motors):.1f} C")
        q0 = max(stats["qvel_max"][: max(1, min(50, len(stats["qvel_max"])))], default=0.0)
        print(f"[SMOKE] startup |qvel| max  : {q0:.3f}  (first ~1 s)")
        if settings.auto_demo and settings.colony_phase <= 2 and sim.time >= 80.0:
            clear_ok = cs.boulder_clear_dist() > 0.0
            print(f"[SMOKE] monolith pad clear  : {'OK' if clear_ok else 'FAIL'} ({cs.boulder_clear_dist():+.2f} m)")
            ok = ok and clear_ok
    if trial_row is not None:
        print(f"[SMOKE] trial row           : {trial_row}")
        print(f"[SMOKE] trials.csv          : {sim.last_trial_path}")

    schema_roll, schema_trial = parse_schema_columns()
    hdr_ok = schema_roll == ROLLOUT_COLUMNS
    print(f"[SMOKE] SCHEMA 2.1-2.3 cols : {len(schema_roll)} parsed, match={'OK' if hdr_ok else 'FAIL'}")
    tri_ok = schema_trial == TRIAL_COLUMNS
    print(f"[SMOKE] SCHEMA 4 trial cols : {len(schema_trial)} parsed, match={'OK' if tri_ok else 'FAIL'}")
    ok = ok and hdr_ok and tri_ok
    if rec_path is not None:
        with rec_path.open(newline="") as fh:
            rows = list(csv.reader(fh))
        file_hdr_ok = rows[0] == schema_roll
        arr = np.array(rows[1:], dtype=np.float64)
        dts = np.diff(arr[:, 0])
        nondeg = [c for j, c in enumerate(rows[0]) if np.ptp(arr[:, j]) > 1e-9]
        print(f"[SMOKE] rollout CSV         : {rec_path} rows={rec_rows} header={'OK' if file_hdr_ok else 'FAIL'}")
        print(f"[SMOKE] sample dt           : min {dts.min():.4f} max {dts.max():.4f} s")
        print(f"[SMOKE] non-degenerate cols : {len(nondeg)}/{len(rows[0])}")
        ok = ok and file_hdr_ok and bool(np.all(np.isfinite(arr)))
    print(f"[SMOKE] RESULT: {'PASS' if ok else 'FAIL'}")
    print("=" * 72)
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# Offscreen screenshot capture (pure-Python PNG writer, no Pillow)
# ---------------------------------------------------------------------------

def write_png(path: Path, rgb: np.ndarray) -> None:
    """Minimal RGB8 PNG encoder using zlib + struct (top-down rows)."""
    h, w, _ = rgb.shape
    raw = np.concatenate([np.zeros((h, 1), dtype=np.uint8), rgb.reshape(h, w * 3)], axis=1)

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw.tobytes(), 6))
           + chunk(b"IEND", b""))
    path.write_bytes(png)


@dataclass
class Shot:
    fname: str
    scenario: str
    visor: bool = True
    view: str = "fwd"
    t: float = 6.0
    ui: float = 1.0
    hud: str = "full"
    pip: bool = True
    cam: Optional[Tuple[Tuple[float, float, float], float, float, float]] = None  # lookat, dist, az, el


SHOTS = [
    Shot("01_wander_visor.png", "wander", True, "fwd", 6.0),
    Shot("02_trailer_visor_overview.png", "trailer", True, "fwd", 10.5),
    Shot("03_trailer_baseline.png", "trailer", False, "fwd", 10.5),
    Shot("04_trailer_visor_rear_cam.png", "trailer", True, "rear", 10.5),
    Shot("05_crane_visor.png", "crane", True, "fwd", 6.5),
    Shot("06_crane_baseline.png", "crane", False, "fwd", 6.5),
    Shot("07_trailer_visor_hidpi150.png", "trailer", True, "rear", 10.5, 1.5),
    Shot("08_trailer_docked_visor.png", "trailer", True, "rear", 17.0),
    Shot("09_crane_touchdown_visor.png", "crane", True, "fwd", 15.8),
]


class HiddenGL:
    """Hidden GLFW window providing the OpenGL context for offscreen capture."""

    def __init__(self, width: int, height: int):
        from mujoco.glfw import glfw
        self.glfw = glfw
        if not glfw.init():
            raise RuntimeError("GLFW init failed")
        glfw.window_hint(glfw.VISIBLE, glfw.FALSE)
        self.window = glfw.create_window(width, height, "VISOR capture", None, None)
        if not self.window:
            glfw.terminate()
            raise RuntimeError("could not create hidden GLFW window")
        glfw.make_context_current(self.window)

    def close(self) -> None:
        self.glfw.destroy_window(self.window)
        self.glfw.terminate()


def read_rgb(rend: "VisorRenderer", width: int, height: int) -> np.ndarray:
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    mujoco.mjr_readPixels(rgb, None, mujoco.MjrRect(0, 0, width, height), rend.ctx)
    return np.flipud(rgb)


def run_until(sim: VisorSim, t: float) -> None:
    while sim.time < t - 1e-9:
        sim.step_frame(OperatorInput())


def _apply_cam(rend: "VisorRenderer", cam) -> None:
    if cam is None:
        return
    lookat, dist, az, el = cam
    rend.cam.lookat[:] = lookat
    rend.cam.distance, rend.cam.azimuth, rend.cam.elevation = dist, az, el


def capture_screenshots(out_dir: Path, base: SimSettings, width: int = WINDOW_W, height: int = WINDOW_H) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        gl = HiddenGL(width, height)
    except RuntimeError as exc:
        print(f"[CAPTURE] {exc}")
        return 1
    sims: Dict[str, VisorSim] = {}
    try:
        for shot in sorted(SHOTS, key=lambda s: (s.scenario, s.t)):
            sim = sims.get(shot.scenario)
            if sim is None or sim.time > shot.t + 1e-6:
                if sim is not None:
                    sim.close()
                st = SimSettings(**{**base.__dict__, "scenario": shot.scenario, "auto_demo": True})
                sim = sims[shot.scenario] = VisorSim(st)
            run_until(sim, shot.t)
            sim.visor_on = shot.visor
            rend = VisorRenderer(sim, shot.ui)
            rend.pilot_view, rend.hud_mode, rend.show_pip = shot.view, shot.hud, shot.pip
            _apply_cam(rend, shot.cam)
            rend.render(width, height, offscreen=True)
            rgb = read_rgb(rend, width, height)
            write_png(out_dir / shot.fname, rgb)
            print(f"[CAPTURE] {shot.fname}: t={sim.time:.1f}s visor={shot.visor} view={shot.view} "
                  f"ui={shot.ui}{_capture_extra(sim)} mean_px={rgb.mean():.1f}")
            rend.free()
    finally:
        for s in sims.values():
            s.close()
        gl.close()
    return 0


def _capture_extra(sim: VisorSim) -> str:
    if sim.trailer is not None:
        tr = sim.trailer
        dk = sim.overlay.get("dock", {})
        return (f" hitch={math.degrees(tr.psi):+.1f}deg gap={tr.dock_gap:.2f} lat={tr.dock_lat:+.2f} "
                f"gate={['G', 'A', 'R'][int(dk.get('status', 0))]} docked={tr.docked}")
    if sim.crane is not None:
        c = sim.crane
        return (f" sway={math.degrees(math.hypot(*c.sway)):.1f}deg T={c.tension:.0f}N "
                f"fit={sim.overlay['crane']['status']:.0f} latched={c.latched} phase='{sim.demo_phase}'")
    if sim.colony is not None:
        cs = sim.colony
        return (f" phase={cs.phase} clear={cs.boulder_clear_dist():+.2f} fill={float(np.mean(cs.fill)):.2f} "
                f"online={cs.mated} team='{cs.target_label()}'")
    return ""


# --- video encoding (ffmpeg pipe -> imageio / cv2 -> pure-NumPy GIF) ----------------

def find_ffmpeg() -> Optional[str]:
    import shutil
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # optional: imageio-ffmpeg ships a static binary (no PATH needed)
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def write_gif(path: Path, frames: Sequence[np.ndarray], fps: float) -> None:
    """
    Pure-NumPy animated GIF writer (no Pillow): fixed 6x7x6 colour cube and
    'uncompressed' LZW (9-bit literal codes + periodic CLEAR), fully vectorized.
    """
    lv_r, lv_g, lv_b = 6, 7, 6
    pal = np.zeros((256, 3), dtype=np.uint8)
    idx = 0
    for r in range(lv_r):
        for g in range(lv_g):
            for b in range(lv_b):
                pal[idx] = (r * 255 // (lv_r - 1), g * 255 // (lv_g - 1), b * 255 // (lv_b - 1))
                idx += 1
    h, w, _ = frames[0].shape
    delay = max(2, int(round(100.0 / fps)))
    out = bytearray(b"GIF89a" + struct.pack("<HHBBB", w, h, 0xF7, 0, 0) + pal.tobytes())
    out += b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"  # loop forever
    for f in frames:
        q = ((f[..., 0].astype(np.uint16) * (lv_r - 1) + 127) // 255 * (lv_g * lv_b)
             + (f[..., 1].astype(np.uint16) * (lv_g - 1) + 127) // 255 * lv_b
             + (f[..., 2].astype(np.uint16) * (lv_b - 1) + 127) // 255).reshape(-1)
        chunk = 250
        n = len(q)
        nblk = (n + chunk - 1) // chunk
        codes = np.full(nblk * (chunk + 1) + 1, 256, dtype=np.uint16)
        body = np.full(nblk * chunk, 0xFFFF, dtype=np.uint16)
        body[:n] = q
        codes[: nblk * (chunk + 1)].reshape(nblk, chunk + 1)[:, 1:] = body.reshape(nblk, chunk)
        codes = codes[codes != 0xFFFF]
        codes = np.append(codes, 257)  # EOI
        bits = ((codes[:, None] >> np.arange(9, dtype=np.uint16)) & 1).astype(np.uint8).reshape(-1)
        data = np.packbits(bits, bitorder="little").tobytes()
        out += b"\x21\xf9\x04\x04" + struct.pack("<H", delay) + b"\x00\x00"
        out += b"\x2c" + struct.pack("<HHHHB", 0, 0, w, h, 0) + b"\x08"
        for i in range(0, len(data), 255):
            blk = data[i:i + 255]
            out += bytes([len(blk)]) + blk
        out += b"\x00"
    out += b"\x3b"
    path.write_bytes(bytes(out))


class VideoWriter:
    """Pipes RGB24 frames to ffmpeg (libx264 / yuv420p / +faststart); falls back cleanly."""

    def __init__(self, path: Path, width: int, height: int, fps: float):
        self.path = Path(path)
        self.w, self.h, self.fps = width, height, fps
        self.proc = None
        self.cv = None
        self.gif_frames: List[np.ndarray] = []
        self.backend = "gif"
        self.n = 0
        exe = find_ffmpeg()
        if exe:
            import subprocess
            cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
                   "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(self.path.with_suffix(".mp4"))]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                self.backend = "ffmpeg"
                self.path = self.path.with_suffix(".mp4")
                return
            except OSError:
                self.proc = None
        try:  # optional OpenCV
            import cv2  # type: ignore
            self.cv = cv2.VideoWriter(str(self.path.with_suffix(".mp4")), cv2.VideoWriter_fourcc(*"mp4v"),
                                      fps, (width, height))
            if self.cv.isOpened():
                self.backend = "cv2"
                self.path = self.path.with_suffix(".mp4")
                return
            self.cv = None
        except Exception:
            self.cv = None
        self.path = self.path.with_suffix(".gif")

    def write(self, rgb: np.ndarray) -> None:
        self.n += 1
        if self.proc is not None:
            self.proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        elif self.cv is not None:
            self.cv.write(np.ascontiguousarray(rgb[..., ::-1]))
        elif self.n % 2 == 1:  # GIF fallback: half-res @ fps/2
            self.gif_frames.append(rgb[::2, ::2].copy())

    def close(self) -> Path:
        if self.proc is not None:
            self.proc.stdin.close()
            self.proc.wait()
        elif self.cv is not None:
            self.cv.release()
        elif self.gif_frames:
            write_gif(self.path, self.gif_frames, self.fps / 2.0)
        return self.path


def write_storyboard(path: Path, panels: Sequence[np.ndarray], gap: int = 8) -> None:
    """Contact sheet: panels downscaled 2x and laid out left -> right."""
    small = [p[::2, ::2] for p in panels]
    h = max(s.shape[0] for s in small)
    w = sum(s.shape[1] for s in small) + gap * (len(small) + 1)
    sheet = np.full((h + 2 * gap, w, 3), 18, dtype=np.uint8)
    x = gap
    for s in small:
        sheet[gap:gap + s.shape[0], x:x + s.shape[1]] = s
        x += s.shape[1] + gap
    write_png(path, sheet)


@dataclass
class VideoSpec:
    name: str
    scenario: str
    t0: float
    duration: float
    board: Tuple[float, float, float]          # storyboard times (start, mid, end)
    cam: Optional[Tuple[Tuple[float, float, float], float, float, float]] = None
    follow: bool = False
    rear_cam_at: Optional[float] = None
    split: bool = False
    colony_phase: int = 1


VIDEOS = [
    VideoSpec("01_wander_visor", "wander", 0.0, 8.0, (0.2, 4.0, 7.9), follow=True,
              cam=((0.0, 0.0, 1.5), 15.0, 120.0, -32.0)),
    VideoSpec("02_trailer_docking_visor", "trailer", 0.0, 17.0, (1.0, 7.5, 16.9), rear_cam_at=8.0),
    VideoSpec("03_crane_offload_visor", "crane", 0.0, 18.5, (1.8, 6.5, 16.9)),
    VideoSpec("04_crane_baseline_vs_visor_split", "crane", 3.0, 10.0, (3.2, 7.5, 12.9), split=True,
              cam=((1.4, -0.9, TB_BASE + 1.6), 10.5, 62.0, -18.0)),
    # Scenario C review segments (gitignored under verification_artifacts/videos/)
    VideoSpec("05_colony_survey_and_boulder_push", "colony", 18.0, 62.0, (20.0, 48.0, 78.0),
              colony_phase=1, cam=((1.5, 0.2, 1.5), 13.0, 105.0, -26.0)),
    VideoSpec("06_colony_oru_swap_and_berm", "colony", 0.0, 100.0, (5.0, 50.0, 95.0),
              colony_phase=3, cam=((0.5, -8.0, 1.4), 16.0, 140.0, -30.0)),
    VideoSpec("07_colony_truss_and_cable_commissioning", "colony", 0.0, 155.0, (30.0, 80.0, 150.0),
              colony_phase=5, cam=(( -2.0, -6.5, 1.5), 15.0, 145.0, -24.0)),
    VideoSpec("08_colony_baseline_vs_visor_split", "colony", 25.0, 35.0, (26.0, 40.0, 58.0),
              colony_phase=2, split=True, cam=((1.8, 0.15, 1.55), 11.5, 100.0, -24.0)),
]


def capture_videos(out_dir: Path, base: SimSettings, width: int = 1280, height: int = 720,
                   fps: float = 20.0, only: Optional[Sequence[str]] = None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        gl = HiddenGL(width, height)
    except RuntimeError as exc:
        print(f"[VIDEO] {exc}")
        return 1
    try:
        for spec in VIDEOS:
            if only and not any(o in spec.name for o in only):
                continue
            t_wall = time.time()
            st = SimSettings(**{**base.__dict__, "scenario": spec.scenario, "auto_demo": True,
                                "colony_phase": spec.colony_phase})
            sim = VisorSim(st)
            run_until(sim, spec.t0)
            rend = VisorRenderer(sim, 1.0)
            rend.hud_mode = "compact"
            rend.show_pip = not spec.split
            _apply_cam(rend, spec.cam)
            if spec.follow:
                rend.cam.follow = True
                rend.cam.lookat[:] = sim.selected.pos
            writer = VideoWriter(out_dir / spec.name, width, height, fps)
            board_t = list(spec.board)
            panels: List[np.ndarray] = []
            n_frames = int(round(spec.duration * fps))
            for k in range(n_frames):
                run_until(sim, spec.t0 + k / fps)
                if spec.rear_cam_at is not None:
                    rend.pilot_view = "rear" if sim.time >= spec.rear_cam_at else "fwd"
                if spec.split:
                    half = width // 2
                    for i, on in enumerate((False, True)):
                        sim.visor_on = on
                        rend.render(width, height, offscreen=True,
                                    viewport=mujoco.MjrRect(i * half, 0, half, height))
                    mujoco.mjr_rectangle(mujoco.MjrRect(half - 2, 0, 4, height), 0.9, 0.9, 0.9, 1.0)
                else:
                    sim.visor_on = True
                    rend.render(width, height, offscreen=True)
                rgb = read_rgb(rend, width, height)
                writer.write(rgb)
                if board_t and sim.time >= board_t[0] - 1e-6:
                    panels.append(rgb.copy())
                    board_t.pop(0)
            if board_t:
                panels.append(rgb.copy())
            path = writer.close()
            write_storyboard(out_dir / f"{spec.name}_storyboard.png", panels[:3])
            print(f"[VIDEO] {path.name}: {n_frames} frames @ {fps:g} fps = {n_frames / fps:.1f} s "
                  f"({writer.backend}, {width}x{height}) t={spec.t0:.1f}-{sim.time:.1f}s"
                  f"{_capture_extra(sim)} wall={time.time() - t_wall:.0f}s")
            rend.free()
            sim.close()
    finally:
        gl.close()
    return 0


PAPER_SHOTS = [
    Shot("fig_trailer_scurve_visor.png", "trailer", True, "fwd", 10.5, hud="compact", pip=False),
    Shot("fig_trailer_scurve_baseline.png", "trailer", False, "fwd", 10.5, hud="compact", pip=False),
    Shot("fig_trailer_docked_visor.png", "trailer", True, "fwd", 17.0, hud="compact", pip=False,
         cam=((-8.6, 0.0, TA_BASE + 0.8), 7.5, 215.0, -24.0)),
    Shot("fig_crane_sway_visor.png", "crane", True, "fwd", 6.5, hud="compact", pip=False),
    Shot("fig_crane_sway_baseline.png", "crane", False, "fwd", 6.5, hud="compact", pip=False),
    Shot("fig_crane_touchdown_visor.png", "crane", True, "fwd", 15.6, hud="compact", pip=False,
         cam=((1.8, -0.3, TB_BASE + 1.3), 7.0, 62.0, -24.0)),
    Shot("fig_wander_visor.png", "wander", True, "fwd", 6.0, hud="compact", pip=False),
]


def capture_paper_figures(out_dir: Path, base: SimSettings, hud: bool = True,
                          width: int = 1920, height: int = 1080) -> int:
    """Clean high-contrast SpaceOps 2027 figure captures (no PiP; compact or no HUD)."""
    global SHOTS
    shots = [Shot(**{**s.__dict__, "hud": "compact" if hud else "none"}) for s in PAPER_SHOTS]
    saved, SHOTS = SHOTS, shots
    try:
        return capture_screenshots(out_dir, base, width, height)
    finally:
        SHOTS = saved


# ---------------------------------------------------------------------------
# Skid-steer calibration helper
# ---------------------------------------------------------------------------

def run_calibration() -> int:
    """Measure achieved v / wz for fixed wheel commands (sets SKID_KV / SKID_KW)."""
    for label, l, r in (("straight", 5.0, 5.0), ("spin", -3.0, 3.0), ("arc", 3.0, 5.0)):
        sim = VisorSim(SimSettings(scenario="crane"))
        rover = sim.selected
        rover.cmd.mode = "MANUAL"
        vs, ws = [], []
        for i in range(400):
            rover.cmd.left, rover.cmd.right = l, r
            sim.fleet.write_controls(sim.data)
            for _ in range(SUBSTEPS):
                mujoco.mj_step(sim.model, sim.data)
            sim._post_frame()
            if i > 100:
                vs.append(rover.v_body)
                ws.append((rover.mat @ sim.data.qvel[rover.qvel_adr + 3 : rover.qvel_adr + 6])[2])
        iv = WHEEL_R * 0.5 * (l + r)
        iw = WHEEL_R * (r - l) / (2 * HALF_TRACK)
        print(f"[CAL] {label:8s} v={np.mean(vs):+.3f} (ideal {iv:+.3f})  wz={np.mean(ws):+.3f} (ideal {iw:+.3f})")
    return 0

