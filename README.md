# VISOR: Visual Intelligence and Spatial Overlays for Robotic-control

**VISOR** is an operational decision-support and supervisory control framework designed for planetary multi-robot surface missions (Lunar and Martian exploration). Developed in support of our accepted **SpaceOps 2027** oral presentation (*"VISOR: Predictive Telemetry Overlays and Spatial Affordances for Planetary Multi-Robot Supervisory Control"*), this repository houses the initial simulation testbed, predictive telemetry pipeline, and spatial affordance visualizations.

---

## Overview

Remote teleoperation of robotic systems on the Lunar and Martian surface introduces commanding delays due to light-time latency and communication bandwidth limits. Conventional control setups force operators to divide attention between delayed video feeds and separate tabular telemetry displays.

VISOR bridges human oversight with multi-agent robotic execution by translating telemetry and physical constraints into intuitive **spatial visual affordances**—self-explanatory 3D graphical cues projected directly into an exocentric operational view:
* **Predictive Trajectory Overlays:** Forward-projected path ribbons (rendered as a green gradient corridor) showing expected rover motion and sweeping width ahead of delayed execution.
* **Simulated Rangefinder & Hazard Sensing:** Real-time raycast obstacle detection visualizing clearance corridors around lunar boulders and uneven terrain.
* **Dynamic Keep-Out Envelopes:** Spatial safety boundaries that expand or contract based on velocity and state-forecast uncertainty.
* **Predictive Ghost Rovers:** Semi-transparent chassis avatars projected to `t + latency` along the trajectory ribbon, with uncertainty rings that grow as Earth–Moon delay increases.
* **Semi-Autonomous Supervisory Control:** Seamless switching between autonomous multi-robot task execution and direct manual waypoint/WASD override via keyboard or on-screen HUD buttons.
* **Front Pilot Camera (PiP):** First-person mast view of the selected rover inset beside the exocentric overview, carrying the same trajectory and rangefinder overlays.

---

## Quick Start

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

### 3. Run the MVP testbed
```bash
python visor.py
```

The simulation opens a custom GLFW window over a **~100 m × 100 m** lunar south-pole arena (10× the original surface area) with procedural hills, impact craters, regolith berms, rock obstacles, a multi-rover fleet, interactive HUD controls, Picture-in-Picture pilot camera, and Earth–Moon latency ghost overlays.

---

## Lunar South Pole Arena

* **10× surface area:** Operating zone is approximately **100 m × 100 m** (heightfield half-size 50 m), with a **256 × 256** elevation grid so terrain triangles stay crisp at the larger scale.
* **Procedural features:** Rolling hills and ridges, distinct impact craters (depressed bowls with raised ejecta rims), raised regolith berms around a designated construction/landing pad, and scattered high-friction boulder obstacles.
* **South-pole lighting:** Pitch-black sky, low ambient fill, and a very low-elevation directional sun (~7° above the horizon) casting long, high-contrast shadows. Each rover carries subtle forward headlights so hazards remain visible in crater shadow.
* **Lunar gravity:** `0 0 -1.62` m/s².

---

## Controls

### Rover selection & driving
| Input | Action |
|-------|--------|
| Click `[ Rover 1 ]` / `[ Rover 2 ]` / `[ Rover 3 ]` | Select rover for supervisory control |
| `1` / `2` / `3` | Select rover by ID (synced with HUD buttons) |
| `Tab` | Cycle selected rover |
| `W` / `A` / `S` / `D` | Hold to drive (forward / turn left / reverse / turn right) |
| `Space` or click `[ Auto Wander ]` | Brake and return selected rover to autonomous wander |

The selected rover is highlighted with a glowing selection ring in the 3D scene and an active HUD button state.

### Earth–Moon latency & ghost overlay
| Input | Action |
|-------|--------|
| Drag **Earth–Moon Latency (s)** slider | Set one-way delay in **0.0–5.0 s** (default **2.6 s**) |
| `[` / `]` | Step latency −/+ **0.25 s** |

The predictive **ghost rover** (translucent green/cyan chassis, wheels, and arm silhouette) is placed at the kinematic forecast pose `t + latency`. Its keep-out ring expands as latency increases so operators see the growing uncertainty envelope along the green trajectory ribbon.

### Camera
| Input | Action |
|-------|--------|
| Left-click + drag *(outside HUD widgets)* | Orbit azimuth / elevation |
| Right-click + drag | Orbit azimuth / elevation |
| Middle-click + drag | Pan across the 10× arena |
| Shift + left-click + drag | Pan |
| Scroll wheel | Zoom (overview ↔ close-up) |
| `C` | Toggle smooth camera follow on the selected rover |
| `R` | Reset exocentric overview camera |

### Picture-in-Picture Pilot Cam
A bottom-right inset viewport labeled **`PILOT CAM — ROVER X`** shows the first-person forward mast perspective of the currently selected rover. The same green-gradient trajectory ribbon and rangefinder hazard rays are rendered in this view so operators can supervise from both exocentric and egocentric perspectives.

---

## Optional MoonBot Assets

VISOR ships a procedural multi-rover MJCF scene so the testbed runs with **no external binary assets**.

To optionally load open-source [MoonBot](https://github.com/maneetchatterjee/MoonBot) MJCF/XML models when available:

```bash
mkdir -p assets/moonbot
git clone https://github.com/maneetchatterjee/MoonBot.git assets/moonbot
```

If valid MJCF/XML files are discovered under `assets/moonbot/`, VISOR reports them and keeps the procedural fleet as the guaranteed runnable path (merge hook ready for later milestones).

---

## Architecture (MVP)

`visor.py` is a self-contained MuJoCo + GLFW testbed that provides:

* Lunar south-pole gravity, lighting, and a 10× procedural heightfield (hills, craters, berms, rocks)
* Multi-rover fleet with corrected six-wheel axle/cylinder orientation (hinge about `+Y`, disc in the `XZ` plane) plus articulated arm placeholders and headlights
* Default autonomous wander with `mj_ray` rangefinder hazard avoidance
* Clickable HUD rover buttons, Auto Wander toggle, and Earth–Moon latency slider
* WASD supervisory override for the selected rover
* Green-gradient predictive trajectory ribbons, rangefinder beams, keep-out envelopes, selection glow, and latency-driven ghost avatars
* Dual-viewport rendering: exocentric overview + PiP front pilot camera

Milestone hooks for ROS 2 latency bridging, At-GRU forecasting, PINN regularization, and full spatial-affordance / HITL validation remain as technical TODOs inside `visor.py`.

---

## Roadmap (SpaceOps 2027)

1. **Milestone 1 — Current MVP:** MuJoCo multi-rover lunar terrain testbed, `mj_ray` rangefinders, kinematic rollout green-gradient trajectory overlays, WASD supervisory override, PiP pilot cam, and interactive latency ghost visualization.
2. **Milestone 2 — ROS 2 & Latency Injection Bridge:** Wrap the sim state/command loop in ROS 2 nodes with configurable Earth–Moon light-time latency (1.5–3.0 s) and intermittent comm-drop buffers; sync schemas with Space Teams PRO (STP). The HUD latency slider already exposes the delay parameter the bridge will consume.
3. **Milestone 3 — At-GRU Time-Series Telemetry Forecasting:** Replace simple kinematic rollout with a channel-independent Attention-Gated Recurrent Unit predicting multi-step joint kinematics, wheel motor currents, and thermal accumulation.
4. **Milestone 4 — PINN Regularization:** Couple At-GRU forecasts with physics-informed loss constraints from rigid-body rocker-bogie kinematics, wheel–regolith contact/slip, and electro-thermal limits to bound predictions and scale uncertainty keep-out zones.
5. **Milestone 5 — Full Spatial Affordance Suite & HITL:** Stress-gradient heatmaps on manipulator links, directional audio alerts, comparative benchmarking (2D tabular console vs. VISOR), and preliminary physical rover/arm lab trials.

---

## Citation

If you use VISOR in academic or operational work, please cite the SpaceOps 2027 presentation:

> *VISOR: Predictive Telemetry Overlays and Spatial Affordances for Planetary Multi-Robot Supervisory Control* (SpaceOps 2027, oral).

---

## License

See [LICENSE](LICENSE) for terms.
