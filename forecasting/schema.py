"""SCHEMA.md v1, 10 Hz. Keep the raw CSV contract separate from learned features."""

from dataclasses import dataclass
import math

HZ = 10
LOOKBACK = 50
MAX_STEPS = 80
POSE = ("x", "y", "z", "roll", "pitch", "yaw")
VELOCITY = ("vx", "vy", "wz")
DRIVE = ("motor_current", "motor_temp")
CONTROLS = ("u_v_cmd", "u_w_cmd", "track_err_v")
IMU = ("imu_ax", "imu_ay", "imu_az", "imu_wx", "imu_wy", "imu_wz")
LOAD = ("terrain_pitch", "terrain_roll", "wheel_slip", "wheel_torque")
CORE = ("timestamp", "rtt_ms") + POSE + VELOCITY + CONTROLS + IMU + LOAD + DRIVE
TRAILER = ("hitch_angle", "trailer_x", "trailer_y", "trailer_yaw")
CRANE = ("boom_yaw", "boom_pitch", "cable_length", "payload_x", "payload_y",
         "payload_z", "sway_x", "sway_y", "sway_vx", "sway_vy",
         "hoist_tension", "hoist_current", "hoist_temp")
COLUMNS = CORE + TRAILER + CRANE
INDEX = {name: i for i, name in enumerate(COLUMNS)}


@dataclass(frozen=True)
class Scenario:
    targets: tuple[str, ...]
    covariates: tuple[str, ...]
    aux: tuple[str, ...]
    activity: tuple[str, ...]

    @property
    def features(self):
        return self.targets + self.covariates


TRAILER_AUX = ("hitch_angle",) + DRIVE + TRAILER[1:] + VELOCITY
CRANE_AUX = ("sway_x", "sway_y", "hoist_current", "hoist_temp",
             "sway_vx", "sway_vy", "hoist_tension", "payload_x", "payload_y", "payload_z")
SCENARIOS = {
    "trailer": Scenario(POSE + TRAILER_AUX, CONTROLS + IMU + LOAD, TRAILER_AUX,
                        ("x", "y", "hitch_angle", "trailer_x", "trailer_y")),
    # The carrier stays parked during offload. The boom and cable are measured inputs.
    "crane": Scenario(CRANE_AUX, ("boom_yaw", "boom_pitch", "cable_length"), CRANE_AUX,
                      ("boom_yaw", "boom_pitch", "cable_length", "payload_x",
                       "payload_y", "payload_z", "sway_x", "sway_y")),
}


def steps(horizon_s):
    if not math.isfinite(horizon_s) or not 1 <= horizon_s <= MAX_STEPS / HZ:
        raise ValueError("Forecast horizon must be between 1 and 8 seconds")
    return round(horizon_s * HZ)


def indices(names):
    return [INDEX[name] for name in names]
