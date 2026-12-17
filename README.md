# VISOR: Visual Intelligence and Spatial Overlays for Robotic-control

**VISOR** is a predictive supervisory control and decision-support framework for planetary multi-robot surface construction missions. Developed in support of our **SpaceOps 2027** paper (*"VISOR: Predictive Telemetry Overlays and Spatial Affordances for Planetary Multi-Robot Supervisory Control"*), this repository houses the Phase 1 MuJoCo prototyping testbed, the standalone PyTorch At-GRU + PINN `forecasting/` package, and the interface contracts for migrating into **Space Teams PRO (STP)** via `SpaceTeamsROS`.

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

## Repository Structure

```text
VISOR/
├── visor.py                  # Phase 1 MuJoCo + GLFW prototyping visualizer
├── SCHEMA.md                 # Frozen telemetry channels & VISORPredictor API contract
├── README.md                 # Project overview, controls, and roadmap
├── Images/
│   └── earlyScenarioDraft.jpeg
├── References/               # SpaceOps 2027 literature corpus, references.bib, LITERATURE_REVIEW.md
└── forecasting/              # Standalone PyTorch At-GRU + PINN package (MuJoCo-free core)
    ├── schema.py             # Typed channel definitions synced with SCHEMA.md
    ├── config.py             # Maxon EC-i 52 motor params & model hyperparameters
    ├── motor_model.py        # Electrical current + 1st-order lumped thermal ODE
    ├── dataset.py            # Normalization, rolling windows, idle-window filtering
    ├── model.py              # Channel-independent GRU / At-GRU architectures
    ├── physics.py            # PINN loss terms (hitch kinematics, pendulum sway, gravity)
    ├── train.py              # PyTorch training & checkpointing (TAMU HPRC A100 ready)
    ├── evaluate.py           # sMAPE, MAE, and inference latency benchmarks
    ├── predictor.py          # VISORPredictor real-time inference wrapper
    └── data_gen/             # Isolated simulator rollout recorders (MuJoCo / STP)
```

> **Branching Convention:** Do not push directly to `main`. Use feature branches (e.g., `moksh/at-gru`, `aj/pinn-physics`, `yotam/hprc-cuda`) and keep heavy datasets (`data/*.csv`) and model weights (`checkpoints/*.pt`) out of Git.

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
python visor.py
```

The simulation opens a custom GLFW window over a **100 m x 100 m** lunar south-pole arena (256 x 256 procedural heightfield) with hills, impact craters, regolith berms, boulder obstacles, lunar gravity (`-1.62 m/s^2`), low-elevation south-pole sun lighting, interactive HUD controls, Picture-in-Picture pilot camera, and Earth-Moon latency ghost overlays.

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
| Drag **Earth-Moon Latency (s)** slider | Set round-trip delay in **0.0 to 5.0 s** (default **2.6 s**) |
| `[` / `]` | Step latency -/+ **0.25 s** |

The predictive **ghost rover** (translucent green/cyan silhouette) is placed at the forecast pose `t + latency`. Its keep-out ring expands with latency to visualize the growing spatial uncertainty envelope.

### Camera & Pilot Cam (PiP)
| Input | Action |
|-------|--------|
| Left-click + drag *(outside HUD widgets)* or Right-click + drag | Orbit azimuth / elevation |
| Middle-click + drag or Shift + Left-click + drag | Pan across the arena |
| Scroll wheel | Zoom (overview <-> close-up) |
| `C` | Toggle smooth camera follow on the selected rover |
| `R` | Reset exocentric overview camera |

A bottom-right inset viewport (`PILOT CAM - ROVER X`) renders the forward mast view of the selected rover with the same trajectory ribbon and rangefinder hazard rays.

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