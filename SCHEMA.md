# VISOR Telemetry & Inference Interface Contract (`SCHEMA.md`)

**Version:** 1.0 (Dec 2026 MVP Freeze)  
**Applies to:** `visor.py` (Phase 1 MuJoCo), `forecasting/` (At-GRU + PINN), and `SpaceTeamsROS` (Phase 2 STP)

---

## 1. Sampling, Windowing & Latency Conventions

* **Sampling Rate:** `10 Hz` (`dt = 0.1 s`)
* **Lookback Window (`L`):** `50` steps (`5.0 s` history)
* **Forecast Horizon (`H`):** Configurable `10` to `80` steps (`1.0 s` to `8.0 s`)
* **Latency Sweep (Round-Trip Time, `rtt_ms`):**
  * `0 ms` (Local IVA baseline)
  * `2600 ms` (Nominal direct Earth-Moon)
  * `4000 ms` (Nominal Earth-Moon + relay)
  * `6000 ms` – `8000 ms` (Degraded relay stress test)
* **Reference Drive Motor:** Maxon EC-i 52 (`24 V` nominal, `9.42 A` max continuous)
* **Coordinate Frame:** Right-handed ENU / World frame (`x, y, z` in meters; angles in radians; torques in `N*m`; current in `A`; temperature in `°C`)

---

## 2. Telemetry Channels (CSV / Parquet / Tensor Columns)

All data generators (`data_gen/mujoco_rollout.py` and future `SpaceTeamsROS` recorders) must output these exact column names. Unused scenario columns may be filled with `0.0` or omitted when running single-scenario configs.

### 2.1 Core Rover Channels (MVP Baseline)
| Column | Unit | Description |
| :--- | :--- | :--- |
| `timestamp` | `s` | Monotonic simulation time |
| `rtt_ms` | `ms` | Active injected round-trip latency |
| `x`, `y`, `z` | `m` | Rover base position |
| `roll`, `pitch`, `yaw` | `rad` | Rover base orientation |
| `vx`, `vy`, `wz` | `m/s`, `rad/s` | Linear and yaw angular velocity |
| `u_v_cmd`, `u_w_cmd` | `m/s`, `rad/s` | Operator commanded linear & angular velocity |
| `track_err_v` | `m/s` | Velocity tracking error (`u_v_cmd - vx`) |
| `imu_ax`, `imu_ay`, `imu_az` | `m/s^2` | Body-frame linear acceleration |
| `imu_wx`, `imu_wy`, `imu_wz` | `rad/s` | Body-frame angular rates |
| `terrain_pitch`, `terrain_roll` | `rad` | Local terrain slope / contact normal proxy |
| `wheel_slip` | `unitless` | Slip proxy (`(v_wheel - vx) / max(|v_wheel|, 0.05)`) |
| `wheel_torque` | `N*m` | Aggregate or peak wheel actuator torque |
| `motor_current` | `A` | Estimated/measured drive motor current |
| `motor_temp` | `°C` | Lumped motor winding temperature |

### 2.2 Scenario A Extension: Unpressurized Carrier Trailer
| Column | Unit | Description |
| :--- | :--- | :--- |
| `hitch_angle` | `rad` | Articulated angle between rover and trailer |
| `trailer_x`, `trailer_y`, `trailer_yaw` | `m`, `rad` | Trailer world pose |

### 2.3 Scenario B Extension: Crane-to-Carrier Offloading
| Column | Unit | Description |
| :--- | :--- | :--- |
| `boom_yaw`, `boom_pitch` | `rad` | Crane boom slew and luff angles |
| `cable_length` | `m` | Deployed hoist cable length (`L`) |
| `payload_x`, `payload_y`, `payload_z` | `m` | Suspended habitat module position |
| `sway_x`, `sway_y` | `rad` | Spherical pendulum sway angles |
| `sway_vx`, `sway_vy` | `rad/s` | Pendulum sway angular velocities |
| `hoist_tension` | `N` | Hoist cable tension |
| `hoist_current`, `hoist_temp` | `A`, `°C` | Hoist winch motor current and temperature |

---

## 3. Python Inference Contract (`forecasting/predictor.py`)

`visor.py` and the future ROS 2 node will interact with the forecasting engine exclusively through `VISORPredictor`:

```python
class VISORPredictor:
    def __init__(self, checkpoint_path: str, device: str = "auto"):
        """Load trained At-GRU / PINN weights once at startup."""
        ...

    def predict(
        self,
        telemetry_window: np.ndarray,  # shape: (50, num_input_channels)
        horizon_s: float = 2.6,        # 1.0 to 8.0 seconds
    ) -> dict:
        """
        Returns:
            {
                "pred_pose": np.ndarray,           # shape: (H, 6) -> [x, y, z, roll, pitch, yaw]
                "pred_aux": np.ndarray,            # shape: (H, K) -> [hitch_angle or sway_x/y, current, temp]
                "uncertainty_radius": np.ndarray,  # shape: (H,)   -> 3D keep-out / sway radius (m)
                "limit_breach_prob": float,        # [0.0, 1.0]    -> triggers gated audio alert if > 0.85
                "inference_ms": float,             # wall-clock inference latency for benchmarking
            }
        """
---

## 4. Trial Summary Log (`data/trials/trials.csv`)

`visor.py` appends exactly one row per supervisory-control trial (`[ Start Trial ]` / `[ Stop & Log ]`, hotkey `L`, or `Shift+L` in the crane scenario). Header (exact, in order):

`trial_id,operator_id,scenario,mode,rtt_ms,completion_time_s,idle_wait_pct,boundary_breaches,limit_breaches,nasa_tlx`

| Column | Unit | Description |
| :--- | :--- | :--- |
| `trial_id` | `str` | `<YYYYmmdd-HHMMSS>-<scenario>-<mode>-<delay>` (delay = `preview` or `sim`) |
| `operator_id` | `str` | `--operator-id` CLI value (default `op01`) |
| `scenario` | `str` | `wander`, `trailer` (A), `crane` (B), or `colony` (C) |
| `mode` | `str` | `VISOR` (3D affordances on) or `BASELINE` (raw scene + 2D telemetry) |
| `rtt_ms` | `ms` | Injected round-trip latency at trial start |
| `completion_time_s` | `s` | Simulation time from start to stop |
| `idle_wait_pct` | `%` | Percent (0-100) of trial time with selected-rover speed `< 0.05 m/s` and the crane idle |
| `boundary_breaches` | `count` | Rising-edge events: rock / berm keep-out encroachment, trailer jackknife (`|hitch_angle| > 45 deg`), payload impact outside the carrier bed |
| `limit_breaches` | `count` | Rising-edge events: Maxon EC-i 52 current `> 9.42 A` (debounced 0.2 s), winding temp `> 85 C`, hoist tension `> 120 N` |
| `nasa_tlx` | `0-100` | Left blank by `visor.py`; filled post-trial from the NASA-TLX questionnaire |

---

## 5. Scenario C Column Mapping (Colony Swarm)

Scenario C (colony / swarm) **reuses** the exact 43-column rollout schema and 10-column trial schema unchanged. Physical meanings of existing columns are remapped at write time:

- payload_x/y/z -- active prop: monolith (P1-P2), ORU (P3), berm-rock centroid (P4), truss (P5), cable plug (P6)
- cable_length -- HV power-cable tendon length while laying / plugged
- boom_yaw, boom_pitch -- svc_1 arm yaw and shoulder joints
- hoist_tension -- active sub-team aggregate drive force (N)
- hoist_current, hoist_temp -- peak Maxon EC-i 52 current / winding temp across the active sub-team
- hitch_angle, trailer_x/y/yaw -- truss yaw relative to the selected cradle rover + truss world pose (P5+)

Trial scenario may be colony.
