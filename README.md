# VISOR: Visual Intelligence and Spatial Overlays for Robotic-control

**VISOR** is an operational decision-support and supervisory control framework designed for planetary multi-robot surface missions (Lunar and Martian exploration). Developed in support of our accepted **SpaceOps 2027** oral presentation (*"VISOR: Predictive Telemetry Overlays and Spatial Affordances for Planetary Multi-Robot Supervisory Control"*), this repository houses the initial simulation testbed, predictive telemetry pipeline, and spatial affordance visualizations.

---

## Overview

Remote teleoperation of robotic systems on the Lunar and Martian surface introduces commanding delays due to light-time latency and communication bandwidth limits. Conventional control setups force operators to divide attention between delayed video feeds and separate tabular telemetry displays.

VISOR bridges human oversight with multi-agent robotic execution by translating telemetry and physical constraints into intuitive **spatial visual affordances**—self-explanatory 3D graphical cues projected directly into an exocentric operational view:
* **Predictive Trajectory Overlays:** Forward-projected path ribbons (rendered as a green gradient corridor) showing expected rover motion and sweeping width ahead of delayed execution.
* **Simulated Rangefinder & Hazard Sensing:** Real-time raycast obstacle detection visualizing clearance corridors around lunar boulders and uneven terrain.
* **Dynamic Keep-Out Envelopes:** Spatial safety boundaries that expand or contract based on velocity and state-forecast uncertainty.
* **Semi-Autonomous Supervisory Control:** Seamless switching between autonomous multi-robot task execution and direct manual waypoint/WASD override.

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

The simulation launches a MuJoCo passive viewer over a procedural lunar heightfield with 2–3 rocker-bogie–inspired rovers, autonomous wander + hazard avoidance, and real-time VISOR spatial overlays.

---

## Controls

| Input | Action |
|-------|--------|
| `1` / `2` / `3` | Select rover by ID |
| `Tab` | Cycle selected rover |
| `W` / `A` / `S` / `D` | Manual teleoperation (forward / turn left / reverse / turn right) |
| `Space` | Brake and return selected rover to autonomous wander |
| RMB drag | Orbit / rotate camera |
| Scroll wheel | Zoom |
| MMB drag | Pan |

Default camera is a high-angle exocentric top-down view of the multi-rover operating zone.

---

## Optional MoonBot Assets

VISOR ships a procedural multi-rover MJCF scene so the testbed runs with **no external binary assets**.

To optionally load open-source [MoonBot](https://github.com/maneetchatterjee/MoonBot) MJCF/XML models when available:

```bash
mkdir -p assets/moonbot
git clone https://github.com/maneetchatterjee/MoonBot.git assets/moonbot
```

If valid MJCF/XML files are discovered under `assets/moonbot/`, VISOR will attempt to incorporate them; otherwise it falls back to the in-memory procedural fleet automatically.

---

## Architecture (MVP)

`visor.py` is a self-contained MuJoCo testbed that provides:

* Lunar gravity (`0 0 -1.62`) and procedural uneven regolith heightfield with rock/boulder obstacles
* Multi-rover fleet (simplified six-wheel differential / skid-steer chassis + articulated arm placeholder)
* Default autonomous wander with rangefinder-based hazard avoidance
* WASD supervisory override for the selected rover
* Green-gradient predictive trajectory ribbons, `mj_ray` rangefinder beams, keep-out envelopes, and HUD overlays

Milestone hooks for ROS 2 latency bridging, At-GRU forecasting, PINN regularization, and full spatial-affordance / HITL validation are documented as technical TODOs inside `visor.py`.

---

## Roadmap (SpaceOps 2027)

1. **Milestone 1 — Current MVP:** MuJoCo multi-rover lunar terrain testbed, `mj_ray` rangefinders, kinematic rollout green-gradient trajectory overlays, and WASD supervisory override.
2. **Milestone 2 — ROS 2 & Latency Injection Bridge:** Wrap the sim state/command loop in ROS 2 nodes with configurable Earth–Moon light-time latency (1.5–3.0 s) and intermittent comm-drop buffers; sync schemas with Space Teams PRO (STP).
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
