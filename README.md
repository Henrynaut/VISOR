# VISOR: Visual Intelligence and Spatial Overlays for Robotic-control

**VISOR** is a predictive supervisory control and decision-support framework for planetary multi-robot surface construction missions. Developed in support of our **SpaceOps 2027** paper (*"VISOR: Predictive Telemetry Overlays and Spatial Affordances for Planetary Multi-Robot Supervisory Control"*), this repository houses the Phase 1 MuJoCo prototyping testbed, the standalone PyTorch At-GRU + PINN `forecasting/` package, and the interface contracts for migrating into **Space Teams PRO (STP)** via `SpaceTeamsROS`.

---

## Overview

Remote teleoperation of robotic fleets on the Lunar and Martian surface introduces unavoidable round-trip communication delays (2.6 s to 8.0 s) and bandwidth limits, compounded at the lunar south pole by extreme low-angle lighting and deep shadows. Conventional control setups force operators to divide attention between delayed video feeds and separate 2D tabular telemetry displays, driving slow "move-and-wait" commanding cycles and elevated mental workload.

VISOR bridges human oversight with heterogeneous multi-agent robotic execution by coupling a physics-bounded forecasting engine (channel-independent At-GRU + PINN) with intuitive **spatial visual affordances** projected directly into an exocentric 3D operational view:

* **Predictive Trajectory & Swept-Volume Overlays:** Forward-projected path ribbons (rendered as a green-to-cyan gradient corridor) showing expected rover and articulated trailer motion ahead of delayed execution.
* **Simulated Rangefinder & Hazard Sensing:** Real-time raycast obstacle detection visualizing clearance corridors around lunar boulders, craters, and regolith berms.
* **Dynamic Keep-Out Envelopes & Sway Cones:** Spatial safety boundaries that expand or contract based on velocity, round-trip latency, and state-forecast uncertainty (`uncertainty_radius`), including pendulum sway envelopes and projected drop-zone reticles for crane offloading.
* **Predictive Ghost Avatars:** Semi-transparent chassis, trailer, and suspended payload silhouettes projected to `t + latency` along the forecast horizon so operators see future states before delayed telemetry returns.
* **Gated Stress & Directional Audio Cues:** Color-coded electro-thermal and hoist tension shading paired with targeted directional audio alerts that trigger only when predicted thresholds approach safety limits (`limit_breach_prob > 0.85`), avoiding multimodal cognitive overload.
* **Semi-Autonomous Supervisory Control & Pilot Cam (PiP):** Seamless switching between autonomous task execution and direct manual override, paired with a bottom-right first-person mast view (`PILOT CAM`) carrying the same trajectory and rangefinder overlays.

---

## Target Evaluation Scenarios

To address key multi-robot planetary construction gaps under realistic lunar south-pole lighting (1 to 5 deg sun elevation) and Earth-Moon round-trip delays (0 s local IVA, 2.6 s to 4.0 s nominal Earth-Moon, and 6.0 s to 8.0 s degraded relay), VISOR focuses on two primary benchmark scenarios:

![VISOR Target Evaluation Scenarios](Images/earlyScenarioDraft.jpeg)

* **Scenario A: Unpressurized Carrier Trailer Backing & Corridor Traverse**
  * *Challenge:* Nonholonomic articulated trailer kinematics, jackknife risk under changing payloads, and deep south-pole shadows obscuring terrain hazards.
  * *VISOR Affordances:* Ghosted future rover/trailer avatars, width-aware predictive swept-volume corridors, and dynamically scaling uncertainty keep-out zones.
* **Scenario B: Heterogeneous Crane-to-Carrier Cargo Offloading**
  * *Challenge:* Spherical pendulum payload sway under lunar gravity (`1.62 m/s^2`), hoist motor torque/thermal spikes, and multi-robot alignment under latency.
  * *VISOR Affordances:* Ghosted suspended payload, dynamically scaling sway cone, projected color-coded drop-zone reticle on the carrier bed, and gated directional audio alerts.

---

## Scenario Concept

Phase 1 MuJoCo captures from the live VISOR testbed. The stills and annotated clips below show the spatial affordances operators see during Scenario A docking, Scenario B crane offload, Baseline versus VISOR evaluation, and the multi-rover south-pole patrol.

<table>
  <tr>
    <td width="50%" valign="top">
      <img src="Images/trailer_docking_visor.gif" alt="Scenario A habitat trailer docking with VISOR overlays" width="100%" />
      <p><em>Scenario A reverse S-curve docking with the swept corridor, hitch gauge, rear hitch camera, and green tolerance lock as the habitat module seats in the cradle.</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="Images/trailer_visor_overview.png" alt="Scenario A trailer overview with swept corridor and hitch gauge" width="100%" />
      <p><em>Overview still of the habitat trailer mid-maneuver, showing the predictive swept corridor, ghosted future pose, and color-coded hitch-angle gauge.</em></p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <img src="Images/crane_offload_visor.gif" alt="Scenario B lunar crane offload with VISOR overlays" width="100%" />
      <p><em>Scenario B lunar crane offload with the RK4 sway cone, ghosted suspended payload, drop-zone reticle, and hook release after carrier-bed touchdown.</em></p>
    </td>
    <td width="50%" valign="top">
      <img src="Images/crane_touchdown_visor.png" alt="Scenario B payload seated on the carrier bed" width="100%" />
      <p><em>Touchdown still with the payload seated on the carrier bed and the boom-tip Pilot Cam framing final bed fit.</em></p>
    </td>
  </tr>
</table>

<p align="center">
  <img src="Images/crane_baseline_vs_visor.gif" alt="Baseline versus VISOR crane evaluation split" width="100%" />
</p>
<p><em>Side-by-side evaluation of the same crane maneuver: Baseline shows the raw scene with 2D telemetry only, while VISOR adds the predictive sway cone, ghost payload, and drop-zone reticle.</em></p>

<p align="center">
  <img src="Images/crane_offload_storyboard.png" alt="Three-panel crane offload storyboard from lift to touchdown" width="100%" />
</p>
<p><em>Three-panel crane offload storyboard from lift through peak sway to touchdown, tracking the VISOR cone, ghost payload, and reticle across the maneuver.</em></p>

<p align="center">
  <img src="Images/wander_fleet_visor.gif" alt="Three-rover lunar south-pole patrol with VISOR overlays" width="100%" />
</p>
<p><em>Three-rover lunar south-pole patrol under VISOR, with latency ghost silhouettes, expanding keep-out envelopes, and rangefinder lidar rays across cratered terrain.</em></p>

---

## Architecture

VISOR is structured around a decoupled simulation-to-inference architecture governed by a single telemetry and API contract (`SCHEMA.md`). This allows the exact same forecasting weights to be prototyped locally in MuJoCo, trained and optimized on Texas A&M HPRC A100 GPUs, and deployed into Space Teams PRO via ROS 2 without refactoring model code.

```text
VISOR/
├── visor.py                      # Slim CLI entrypoint (all existing flags; MuJoCo + GLFW live under visor_modules/mujoco_sim)
├── SCHEMA.md                     # Frozen telemetry schema (10 Hz, 5 s lookback, 1-8 s horizon)
├── README.md                     # Project overview, controls, and roadmap
├── Images/
│   └── earlyScenarioDraft.jpeg   # Scenario A & B concept diagram
├── References/                   # SpaceOps 2027 literature corpus, references.bib, LITERATURE_REVIEW.md
├── visor_modules/                # Import-isolated VISOR core (no mujoco / glfw in config..bridges)
│   ├── config.py                 # Constants, lunar g=-1.62, Maxon EC-i 52 specs, enums
│   ├── state.py                  # Rover / Trailer / Crane state, CommsStatus, OverlayBundle
│   ├── dynamics.py               # MaxonECi52Model, trailer kinematics, spherical pendulum RK4, Forecaster
│   ├── comms.py                  # CommandDelayBuffer and LatencyCommChannel (0-8 s RTT / jitter / drops)
│   ├── affordances.py            # AffordancePlanner (simulator-agnostic 3D overlay specs)
│   ├── logging_io.py             # RolloutLogger (43-col 10 Hz CSV) and TrialLogger (10-col trials.csv)
│   ├── bridges/                  # Space Teams PRO / SpaceTeamsROS adapters (rclpy imported lazily)
│   │   ├── base.py               # Abstract SimBridge interface
│   │   ├── ros2_bridge.py        # ROS 2 topic adapter
│   │   └── stp_bridge.py         # Unreal Chaos coordinate and constraint adapter
│   └── mujoco_sim/               # Isolated MuJoCo + GLFW layer (not imported by STP tools)
│       ├── terrain.py            # Procedural regolith albedo, heightfield, lighting helpers
│       ├── scenarios.py          # Wander, Scenario A trailer docking, Scenario B crane offload
│       ├── controller.py         # mj_ray / IMU / tendon sensing, grounding pre-settle, demos
│       ├── renderer.py           # OverlayRenderer, HiDPI HudRenderer, VisorApp
│       └── capture.py            # PNG capture, --paper-figures, --capture-videos + storyboards
└── forecasting/                  # Standalone ML package (zero MuJoCo imports in core modules)
    ├── schema.py                 # Channel indices, units, and typed I/O structs synced with SCHEMA.md
    ├── config.py                 # Maxon EC-i 52 motor parameters & hyperparameters
    ├── motor_model.py            # Wheel torque -> current & 1st-order lumped thermal ODE
    ├── dataset.py                # Normalization, rolling windows, and idle-window filtering
    ├── model.py                  # Channel-independent GRU / At-GRU architectures
    ├── physics.py                # Differentiable PINN loss terms (gravity, hitch, pendulum sway)
    ├── train.py                  # Headless PyTorch training loop (TAMU HPRC A100 ready)
    ├── evaluate.py               # sMAPE, MAE, and PyTorch vs. CUDA inference latency benchmarks
    ├── predictor.py              # VISORPredictor real-time inference interface
    └── data_gen/
        └── mujoco_rollout.py     # Isolated synthetic data generator (STP recorder added in Jan)
```

> **Branching Convention:** Do not push directly to `main`. Use feature branches (e.g., `moksh/at-gru`, `aj/pinn-physics`, `yotam/hprc-cuda`) and keep heavy datasets (`data/*.csv`) and model weights (`checkpoints/*.pt`) out of Git.

### 1. Phase 1 Prototyping Testbed (`visor.py` + `visor_modules/`)
`visor.py` is the CLI entrypoint for the December MVP MuJoCo sandbox. Physics, overlays, HUD, and capture live in `visor_modules/`. Core modules (`config`, `state`, `dynamics`, `comms`, `affordances`, `logging_io`, `bridges`) import neither MuJoCo nor GLFW, so Space Teams PRO / `SpaceTeamsROS` tools can reuse them in January. The MuJoCo + GLFW implementation is isolated in `visor_modules/mujoco_sim/`. The testbed provides:

* Lunar south-pole gravity (`-1.62 m/s^2`), low-elevation directional lighting, and a 10x procedural heightfield (`100 m x 100 m`, hills, craters, regolith berms, and boulder obstacles)
* Multi-rover fleet with corrected six-wheel axle/cylinder orientation (hinge about `+Y`, disc in the `XZ` plane) plus articulated arm placeholders and forward headlights
* Default autonomous wander with `mj_ray` rangefinder hazard avoidance and peer separation
* Clickable HUD rover buttons, Auto Wander toggle, and interactive Earth-Moon latency slider
* WASD supervisory override for the selected rover
* Green-gradient predictive trajectory ribbons, rangefinder beams, dynamic keep-out envelopes, selection glow, and latency-driven ghost avatars
* Dual-viewport rendering: exocentric overview + Picture-in-Picture (PiP) front pilot camera

### 2. Decoupled Forecasting Engine (`forecasting/`)
* **Channel-Independent At-GRU + PINN:** Forecasts multi-second rover poses, articulated trailer hitch angles (Scenario A), crane payload sway angles (Scenario B), and Maxon EC-i 52 electro-thermal states while enforcing lunar gravity, nonholonomic hitch, and spherical pendulum constraints.
* **Unified Inference API (`VISORPredictor`):** Exposes `predict(telemetry_window, horizon_s)` returning predicted trajectories, auxiliary states, per-step `uncertainty_radius` (scaling 3D keep-out rings and sway cones), `limit_breach_prob` (gating directional audio alerts above `0.85`), and wall-clock `inference_ms`.
* **PyTorch-to-CUDA Pipeline:** Experimentation and MVP integration run in pure PyTorch with a NumPy kinematic fallback in `visor.py`. Once tensor shapes freeze in early January, bottleneck operations transition to custom CUDA kernels benchmarked on TAMU HPRC A100 GPUs.

### 3. Phase 2 Operational Twin (Space Teams PRO + `SpaceTeamsROS`)
In January, the MuJoCo state loop swaps cleanly for **Space Teams PRO (Unreal Engine Chaos Physics)** over `SpaceTeamsROS`, adding high-fidelity lunar south pole DEMs, 1 to 5 degree sun elevation lighting, Unreal `UPhysicsConstraintComponent` + `UCableComponent` crane dynamics, and a configurable ROS 2 Latency & Comm-Loss Node across the full round-trip sweep (`0 s`, `2.6 s`, `4.0 s`, and `6.0 to 8.0 s` RTT).

Integration hooks and pseudo-code for the `VISORPredictor` interface, Baseline vs. VISOR evaluation toggle, CSV trial logging, and Scenario A/B assets are documented as technical TODOs directly inside `visor.py`.

---

## Quick Start (Phase 1 MuJoCo Prototype)

### 1. Prerequisites
* Python 3.10+
* MuJoCo (`>= 3.1.0`)
* NumPy

### 2. Installation
```bash
git clone https://github.com/Henrynaut/VISOR.git
cd VISOR
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install mujoco numpy
```

### 3. Run the Prototype Testbed
```bash
python visor.py                                   # 3-rover wander patrol
python visor.py --scenario trailer --auto-demo    # Scenario A: reverse S-curve trailer backing
python visor.py --scenario crane --auto-demo      # Scenario B: lander crane offload
python visor.py --scenario trailer --mode baseline --delay sim --latency 6 --operator-id op02
```

Useful flags: `--record-rollout` (10 Hz SCHEMA 2.1-2.3 CSV in `data/rollouts/`), `--log-trial`, `--headless-smoke N` (no window, N x 20 ms frames, pass/fail checks), `--capture-screenshots DIR` (hidden-window PNG captures), `--capture-videos DIR` (1280x720 @ 20 FPS clips plus 3-panel storyboard PNGs; ffmpeg when available, pure-Python GIF fallback otherwise), `--video-only NAME`, `--paper-figures DIR`, `--paper-no-hud`, `--bridge none|ros2|stp` (default `none`; missing ROS 2 prints a fallback and continues standalone; `--bridge stp` dry-runs without an endpoint), `--bridge-endpoint HOST:PORT`. Generated data (`data/`, `*.csv`, `verification_artifacts/`) is git-ignored.

The simulation opens a custom GLFW window over the lunar south-pole arena with procedural terrain, a multi-rover fleet, interactive HUD controls, Picture-in-Picture pilot camera, and Earth-Moon latency ghost overlays.

---

## Lunar South Pole Arena

* **10x surface area (Phase 1 MuJoCo):** Operating zone is approximately **100 m x 100 m** (heightfield half-size 50 m), with a **256 x 256** elevation grid so terrain triangles stay crisp at the larger scale.
* **Procedural features:** Rolling hills and ridges, distinct impact craters (depressed bowls with raised ejecta rims), raised regolith berms around a designated construction/landing pad (supporting Scenario A pad-backing runs), and scattered high-friction boulder obstacles.
* **South-pole lighting:** Pitch-black sky, low ambient fill, and a low-elevation directional sun (~7 deg above the horizon in the Phase 1 MuJoCo sandbox; transitioning to 1 to 5 deg south-pole solar elevation over authentic lunar DEMs in Phase 2 Space Teams PRO). Each rover carries forward headlights so hazards remain visible in crater shadow.
* **Lunar gravity:** `0 0 -1.62` m/s^2.

---

## Controls

### Rover Selection & Driving
| Input | Action |
|-------|--------|
| Click `[ Rover 1 ]` / `[ Rover 2 ]` / `[ Rover 3 ]` | Select rover for supervisory control |
| `1` / `2` / `3` | Select rover by ID (synced with HUD buttons) |
| `Tab` | Cycle selected rover |
| `W` / `A` / `S` / `D` | Hold to drive (forward / turn left / reverse / turn right) |
| `Space` or click `[ Auto Wander ]` | Brake and return selected rover to autonomous wander |

### Earth-Moon Latency & Ghost Overlay
| Input | Action |
|-------|--------|
| Drag **Earth-Moon Latency (s)** slider | Set round-trip delay in **0.0 to 8.0 s** (default **2.6 s**; ticks at 2.6 / 4.0 / 6.0 s) |
| `[` / `]` | Step latency -/+ **0.25 s** |
| `B` or `[ VISOR: ON ]` / `[ BASELINE ]` | Toggle VISOR affordances vs. baseline (raw scene + 2D telemetry, both viewports) |
| `T` or `[ Delay: PREVIEW ]` / `[ Delay: SIM ]` | PREVIEW = ghosts only; SIM = operator commands pass through a real timestamped RTT delay buffer |
| `L` (`Shift+L` in crane) or `[ Start Trial ]` / `[ Stop & Log ]` | Record a trial row to `data/trials/trials.csv` (SCHEMA Section 4) |
| `G` or `[ Rec CSV ]` | Toggle 10 Hz rollout recording to `data/rollouts/` |
| `F1` / `F2` / `F3` or scenario buttons | Switch Wander / Scenario A Trailer / Scenario B Crane (clean rebuild) |
| `X` or `[ Rays: ON ]` / `[ Rays: OFF ]` | Toggle rangefinder ray overlays |
| `E` or `[ Hook: LATCHED ]` | Scenario B hook latch / release (re-latch needs the hook on the module lugs) |

### Scenario B Crane
| Input | Action |
|-------|--------|
| `J` / `L` | Slew boom left / right |
| `U` / `O` | Luff boom up / down |
| `I` / `K` | Hoist cable in / out |

The predictive **ghost rover** (translucent green/cyan silhouette) is placed at the forecast pose `t + latency`. Its keep-out ring expands with latency to visualize the growing spatial uncertainty envelope.

### Camera & Pilot Cam (PiP)
| Input | Action |
|-------|--------|
| Left-click + drag *(outside HUD widgets)* or Right-click + drag | Orbit azimuth / elevation |
| Middle-click + drag or Shift + Left-click + drag | Pan across the arena |
| Scroll wheel | Zoom (overview <-> close-up) |
| `C` | Toggle smooth camera follow on the selected rover |
| `R` | Reset exocentric overview camera |

A bottom-right inset viewport (`PILOT CAM - ROVER X`) renders the forward mast view of the selected rover with the same trajectory ribbon and rangefinder hazard rays. In Scenario A, `V` toggles between the forward mast cam and a rear hitch cam; in Scenario B the inset is an elevated boom-tip cam framing payload, sway and carrier bed.

---

## Optional MoonBot Assets

VISOR ships a procedural multi-rover MJCF scene so the testbed runs with no external binary assets. To optionally load open-source [MoonBot](https://github.com/maneetchatterjee/MoonBot) MJCF/XML models:

```bash
mkdir -p assets/moonbot
git clone https://github.com/maneetchatterjee/MoonBot.git assets/moonbot
```

---

## Roadmap (SpaceOps 2027)

1. **Phase 1A (Dec 15 - Dec 22) - Contract Freeze & Standalone Prototypes:** Freeze `SCHEMA.md` and `VISORPredictor.predict()`. Build standalone channel-independent PyTorch At-GRU (`forecasting/`), MuJoCo + Gymnasium sloped-incline PINN unit test, and TAMU HPRC (Grace/FASTER) A100 training/profiling harness.
2. **Phase 1B (Dec 23 - Dec 31) - MuJoCo MVP Integration:** Wire At-GRU + PINN forecasts into `visor.py`, add Baseline vs. VISOR toggle with CSV metrics logging, and record the executable December MVP demo.
3. **Phase 2A (Jan 1 - Jan 10) - Space Teams PRO & ROS 2 Migration:** Transition from MuJoCo to Space Teams PRO (Unreal/Chaos Physics) via `SpaceTeamsROS`. Stand up the configurable ROS 2 Latency Node (0 s, 2.6 s, 4.0 s, 6.0 s to 8.0 s RTT) and configure Scenarios A (Carrier Trailer) and B (Unreal `PhysicsConstraint` Crane-to-Carrier).
4. **Phase 2B (Jan 11 - Jan 17) - STP Domain Adaptation & CUDA Optimization:** Fine-tune At-GRU + PINN weights on STP lunar south-pole rollouts with scripted contingencies (slip, sway, thermal ramps). Freeze tensor shapes and deploy custom CUDA kernels on TAMU A100s for real-time multi-agent inference scaling.
5. **Phase 3 (Jan 18 - Jan 31) - Engineering Trials & Paper Draft:** Run Baseline (2D telemetry + delayed Pilot Cam) vs. VISOR trials across the latency sweep, logging completion time, idle wait %, boundary/limit breaches, and NASA-TLX, and complete the SpaceOps 2027 Overleaf manuscript.

---

## Citation

If you use VISOR in academic or operational work, please cite:

> *VISOR: Predictive Telemetry Overlays and Spatial Affordances for Planetary Multi-Robot Supervisory Control* (SpaceOps 2027, Track 10).

---

## License

See [LICENSE](LICENSE) for terms.