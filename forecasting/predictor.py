"""Inference from a 50-row SCHEMA.md window. No graphics or simulator dependency."""

import time

import numpy as np

from .schema import COLUMNS, LOOKBACK, POSE, SCENARIOS, indices, steps


class VISORPredictor:
    def __init__(self, checkpoint_path, device="auto"):
        import torch
        from .model import AttentionGRU

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else (
                "mps" if torch.backends.mps.is_available() else "cpu")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.scenario = ckpt["scenario"]
        self.spec = SCENARIOS[self.scenario]
        if (ckpt["version"] not in (1, 2) or ckpt["columns"] != COLUMNS or
                ckpt["features"] != self.spec.features or ckpt["targets"] != self.spec.targets):
            raise ValueError("Incompatible checkpoint schema")
        self.device = device
        self.horizon = ckpt["horizon"]
        self.mean = ckpt["mean"].to(device)
        self.std = ckpt["std"].to(device)
        self.model = AttentionGRU(len(self.spec.targets), len(self.spec.covariates),
                                  ckpt["hidden"], self.horizon, ckpt["state"].get("lower_bound"))
        self.model.load_state_dict(ckpt["state"])
        self.model.to(device).eval()
        self.residuals = ckpt["residuals"].numpy()
        position = POSE[:3] if self.scenario == "trailer" else ("payload_x", "payload_y", "payload_z")
        xyz = [self.spec.targets.index(k) for k in position]
        distance = np.linalg.norm(self.residuals[:, :, xyz], axis=-1)
        self.radius = np.nanquantile(distance, 0.9, axis=0).astype(np.float32)

    def predict_batch(self, features):
        """Input is a batch in spec.features order, already selected by Windows."""
        import torch

        c = len(self.spec.targets)
        with torch.inference_mode():
            x = features.to(device=self.device, dtype=torch.float32)
            y = self.model((x - self.mean) / self.std)
            return (y * self.std[:c] + self.mean[:c]).cpu().numpy()

    def _breach_fraction(self, prediction):
        """Exploratory empirical frequency under validation residuals, not calibrated."""
        complete = np.isfinite(self.residuals[:, len(prediction) - 1, 0])
        samples = prediction + self.residuals[complete, :len(prediction)]
        names = self.spec.targets
        prefix = "motor" if self.scenario == "trailer" else "hoist"
        high = samples[:, :, names.index(prefix + "_current")] > 9.42
        events = (high[:, :-1] & high[:, 1:]).any(axis=1)
        events |= (samples[:, :, names.index(prefix + "_temp")] > 85).any(axis=1)
        if self.scenario == "crane":
            events |= (samples[:, :, names.index("hoist_tension")] > 120).any(axis=1)
        return float(events.mean())

    def predict(self, telemetry_window: np.ndarray, horizon_s: float = 2.6) -> dict:
        import torch
        from .dataset import validate

        start = time.perf_counter()
        h = steps(horizon_s)
        if h > self.horizon:
            raise ValueError("Requested horizon exceeds checkpoint capacity")
        window = np.asarray(telemetry_window)
        if window.shape != (LOOKBACK, len(COLUMNS)):
            raise ValueError(f"Expected ({LOOKBACK}, {len(COLUMNS)}) raw telemetry")
        validate(window)
        features = torch.tensor(window[:, indices(self.spec.features)], dtype=torch.float32)
        y = self.predict_batch(features.unsqueeze(0))[0, :h]
        if not np.isfinite(y).all():
            raise FloatingPointError("Nonfinite forecast")
        if self.scenario == "trailer":
            pose = y[:, :6]
        else:
            # SCHEMA pred_pose is always the carrier. Suspended payload XYZ is in pred_aux.
            pose = np.repeat(window[-1:, indices(POSE)], h, axis=0).astype(np.float32)
        return {
            "pred_pose": pose,
            "pred_aux": y[:, [self.spec.targets.index(k) for k in self.spec.aux]],
            "uncertainty_radius": self.radius[:h].copy(),
            "limit_breach_prob": self._breach_fraction(y),
            "inference_ms": (time.perf_counter() - start) * 1000,
        }
