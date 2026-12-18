#!/usr/bin/env python3
"""
VISOR - Visual Intelligence and Spatial Overlays for Robotic-control
====================================================================
Phase 1 MuJoCo prototyping testbed (SpaceOps 2027).

``python visor.py`` requires only ``mujoco`` and ``numpy``. Core planning,
telemetry, and bridge classes live in ``visor_modules/`` and import neither
MuJoCo nor GLFW, so Space Teams PRO / SpaceTeamsROS tools can reuse them.

Run:
    python visor.py
    python visor.py --scenario trailer --auto-demo
    python visor.py --scenario crane --auto-demo
    python visor.py --scenario colony --auto-demo
    python visor.py --capture-screenshots verification_artifacts
    python visor.py --capture-videos verification_artifacts/videos

Space Teams PRO hybrid backend (MuJoCo physics server + STP visuals; see visor_modules/bridges/):
    python visor.py --scenario all --export-stp-manifest stp_export     # <scenario>_dem.npy + _manifest.json
    python visor.py --scenario crane --bridge stp --headless-bridge --auto-demo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from visor_modules.bridges.stp_bridge import STP_DEFAULT_CMD_PORT, STP_DEFAULT_HOST, STP_DEFAULT_PORT
from visor_modules.config import (
    LATENCY_DEFAULT,
    LATENCY_MAX,
    LATENCY_MIN,
    MOONBOT_DIR,
    SCENARIO_ALIASES,
    SCENARIOS,
    TC_N_PHASES,
    canonical_scenario,
)
from visor_modules.state import SimSettings


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VISOR Phase 1 MuJoCo testbed (SpaceOps 2027)")
    p.add_argument("--scenario", choices=SCENARIOS + tuple(SCENARIO_ALIASES) + ("all",), default="wander",
                   help="scenario to run (swarm=colony; 'all' only with --export-stp-manifest)")
    p.add_argument("--colony-phase", type=int, default=1, metavar="N",
                   help="(colony) stage the world at mission phase 1-6 (default 1)")
    p.add_argument("--operator-id", default="op01")
    p.add_argument("--latency", type=float, default=LATENCY_DEFAULT, help="initial RTT seconds (0-8)")
    p.add_argument("--mode", choices=("visor", "baseline"), default="visor")
    p.add_argument("--delay", choices=("preview", "sim"), default="preview")
    p.add_argument("--auto-demo", action="store_true", help="run the deterministic scripted maneuver")
    p.add_argument("--record-rollout", action="store_true", help="log 10 Hz SCHEMA.md telemetry CSV")
    p.add_argument("--headless-smoke", type=int, metavar="STEPS", default=0,
                   help="run STEPS 20 ms control frames without a window")
    p.add_argument("--log-trial", action="store_true", help="(headless) log one trial row for the run")
    p.add_argument("--capture-screenshots", metavar="OUT_DIR", default=None)
    p.add_argument("--capture-videos", metavar="OUT_DIR", default=None,
                   help="render 1280x720 @ 20 FPS verification videos + storyboard PNGs")
    p.add_argument("--video-only", nargs="*", default=None, metavar="NAME",
                   help="(with --capture-videos) render only videos whose name contains NAME")
    p.add_argument("--paper-figures", metavar="OUT_DIR", default=None,
                   help="clean 1920x1080 SpaceOps 2027 figure captures (compact HUD, no PiP)")
    p.add_argument("--paper-no-hud", action="store_true", help="(with --paper-figures) omit the compact HUD")
    p.add_argument("--bridge", choices=("none", "ros2", "stp"), default="none",
                   help="optional external bridge (default none: zero extra dependencies)")
    p.add_argument("--bridge-endpoint", default=None, metavar="HOST:PORT",
                   help="(stp) JSON/UDP endpoint; omitted = dry-run (no sockets)")
    g = p.add_argument_group("Space Teams PRO hybrid backend (MuJoCo physics server + STP visuals)")
    g.add_argument("--export-stp-manifest", metavar="OUT_DIR", default=None,
                   help="write <scenario>_dem.npy (float32 m) + <scenario>_manifest.json for the selected "
                        "scenario (or all four with --scenario all), then exit")
    g.add_argument("--headless-bridge", action="store_true",
                   help="(with --bridge stp) run MuJoCo without a window as the physics server, streaming "
                        "STPFramePacket frames and polling reverse commands")
    g.add_argument("--steps", type=int, metavar="N", default=0,
                   help="(with --headless-bridge) stop after N 20 ms control frames (default 0 = run until Ctrl-C)")
    g.add_argument("--stp-host", default=None, metavar="HOST",
                   help=f"STP UDP host (default {STP_DEFAULT_HOST}); any --stp-*/--bridge-endpoint option or "
                        "--headless-bridge makes --bridge stp live, otherwise it stays a socket-free dry-run")
    g.add_argument("--stp-port", type=int, default=None, metavar="PORT",
                   help=f"MuJoCo -> STP frame port (default {STP_DEFAULT_PORT})")
    g.add_argument("--stp-cmd-port", type=int, default=None, metavar="PORT",
                   help=f"STP -> MuJoCo command port MuJoCo listens on (default {STP_DEFAULT_CMD_PORT})")
    g.add_argument("--stp-wait-terrain", action="store_true",
                   help="(headless) wait for STP's terrain_ready handshake before stepping (default off: never blocks)")
    g.add_argument("--stp-rate-hz", type=float, default=50.0, metavar="HZ",
                   help="frame stream rate, clamped to 20-50 Hz (default 50 = every control frame)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", default=None, help="optional forecasting/ checkpoint for VISORPredictor")
    p.add_argument("--calibrate", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.scenario != "all":
        args.scenario = canonical_scenario(args.scenario)
    args.colony_phase = int(min(max(int(args.colony_phase), 1), TC_N_PHASES))
    if args.scenario == "all" and not args.export_stp_manifest:
        p.error("--scenario all is only valid with --export-stp-manifest")
    if args.headless_bridge and args.bridge != "stp":
        p.error("--headless-bridge requires --bridge stp")
    return args


def resolve_stp_endpoint(args: argparse.Namespace) -> Optional[str]:
    """
    ``HOST:PORT`` for a live STP link, or None for the socket-free dry-run. ``--bridge stp`` goes live
    when ``--headless-bridge``, ``--bridge-endpoint`` or any ``--stp-host/-port/-cmd-port/-wait-terrain``
    is given; explicit ``--stp-host`` / ``--stp-port`` override the endpoint's parts.
    """
    if args.bridge != "stp":
        return args.bridge_endpoint
    live = (args.headless_bridge or args.bridge_endpoint or args.stp_wait_terrain
            or any(v is not None for v in (args.stp_host, args.stp_port, args.stp_cmd_port)))
    if not live:
        return None
    ep_host, _, ep_port = (args.bridge_endpoint or "").rpartition(":")
    host = args.stp_host or ep_host or STP_DEFAULT_HOST
    port = args.stp_port if args.stp_port is not None else (int(ep_port) if ep_port else STP_DEFAULT_PORT)
    return f"{host}:{port}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    endpoint = resolve_stp_endpoint(args)
    stp_live = args.bridge == "stp" and endpoint is not None
    pure_physics = bool(args.headless_smoke or args.headless_bridge or args.export_stp_manifest)
    settings = SimSettings(
        scenario="wander" if args.scenario == "all" else args.scenario,
        seed=args.seed,
        latency_s=float(np.clip(args.latency, LATENCY_MIN, LATENCY_MAX)),
        visor_on=args.mode == "visor",
        delay_mode=args.delay.upper(),
        auto_demo=args.auto_demo,
        operator_id=args.operator_id,
        checkpoint=args.checkpoint,
        bridge=args.bridge,
        bridge_endpoint=endpoint,
        texture=not pure_physics,  # albedo is render-only; skip it for physics-only runs
        stp_cmd_port=(args.stp_cmd_port if args.stp_cmd_port is not None else STP_DEFAULT_CMD_PORT) if stp_live else None,
        stp_rate_hz=args.stp_rate_hz,
        stp_wait_terrain=args.stp_wait_terrain,
        colony_phase=args.colony_phase,
    )
    if args.export_stp_manifest or args.headless_bridge:  # hybrid backend: MuJoCo + numpy only, no GLFW / renderer
        from visor_modules.mujoco_sim.controller import run_export_stp_manifest, run_headless_bridge

        if args.export_stp_manifest:
            names = SCENARIOS if args.scenario == "all" else (args.scenario,)
            return run_export_stp_manifest(settings, Path(args.export_stp_manifest), names)
        return run_headless_bridge(settings, steps=args.steps)

    from visor_modules.mujoco_sim.capture import (
        capture_paper_figures,
        capture_screenshots,
        capture_videos,
        run_calibration,
        run_headless_smoke,
    )
    from visor_modules.mujoco_sim.renderer import VisorApp
    from visor_modules.mujoco_sim.scenarios import discover_moonbot_xmls

    if args.calibrate:
        return run_calibration()
    if args.headless_smoke > 0:
        return run_headless_smoke(settings, args.headless_smoke, args.record_rollout, args.log_trial)
    rc = 0
    if args.capture_screenshots:
        rc |= capture_screenshots(Path(args.capture_screenshots), settings)
    if args.capture_videos:
        rc |= capture_videos(Path(args.capture_videos), settings, only=args.video_only)
    if args.paper_figures:
        rc |= capture_paper_figures(Path(args.paper_figures), settings, hud=not args.paper_no_hud)
    if args.capture_screenshots or args.capture_videos or args.paper_figures:
        return rc

    print("=" * 68)
    print(" VISOR - Visual Intelligence and Spatial Overlays for Robotic-control")
    print(" Lunar South Pole Phase 1 Prototype  |  SpaceOps 2027")
    print("=" * 68)
    moonbot = discover_moonbot_xmls(MOONBOT_DIR)
    if moonbot:
        print(f" MoonBot XML candidates detected ({len(moonbot)}); procedural fleet active.")
    print(f" Scenario: {args.scenario}  |  mode={args.mode}  delay={args.delay}  RTT={settings.latency_s:.2f}s")
    print(" Keys: F1-F4 scenario | WASD | B visor | T delay | X rays | L trial | G rec | V cam | E hook | [/] RTT")
    print("-" * 68)
    app = VisorApp(settings, record=args.record_rollout)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
