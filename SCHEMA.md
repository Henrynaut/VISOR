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