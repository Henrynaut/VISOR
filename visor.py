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
    python visor.py --capture-screenshots verification_artifacts
    python visor.py --capture-videos verification_artifacts/videos
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from visor_modules.config import (
    LATENCY_DEFAULT,
    LATENCY_MAX,
    LATENCY_MIN,
    MOONBOT_DIR,
    SCENARIOS,
)
from visor_modules.state import SimSettings


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VISOR Phase 1 MuJoCo testbed (SpaceOps 2027)")
    p.add_argument("--scenario", choices=SCENARIOS, default="wander")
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
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", default=None, help="optional forecasting/ checkpoint for VISORPredictor")
    p.add_argument("--calibrate", action="store_true", help=argparse.SUPPRESS)
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    from visor_modules.mujoco_sim.capture import (
        capture_paper_figures,
        capture_screenshots,
        capture_videos,
        run_calibration,
        run_headless_smoke,
    )
    from visor_modules.mujoco_sim.renderer import VisorApp
    from visor_modules.mujoco_sim.scenarios import discover_moonbot_xmls

    args = parse_args(argv)
    settings = SimSettings(
        scenario=args.scenario,
        seed=args.seed,
        latency_s=float(np.clip(args.latency, LATENCY_MIN, LATENCY_MAX)),
        visor_on=args.mode == "visor",
        delay_mode=args.delay.upper(),
        auto_demo=args.auto_demo,
        operator_id=args.operator_id,
        checkpoint=args.checkpoint,
        bridge=args.bridge,
        bridge_endpoint=args.bridge_endpoint,
        texture=not args.headless_smoke,  # albedo is render-only; skip it for physics smoke runs
    )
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
    print(" Keys: F1-F3 scenario | WASD | B visor | T delay | X rays | L trial | G rec | V cam | E hook | [/] RTT")
    print("-" * 68)
    app = VisorApp(settings, record=args.record_rollout)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
