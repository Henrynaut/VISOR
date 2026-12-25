"""Regression tests for the standalone predictor. No MuJoCo or external rollouts needed."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import _common  # Add the repository root for unittest discovery.
from forecasting import VISORPredictor
from forecasting.schema import COLUMNS, INDEX, SCENARIOS, steps
from visor_modules.logging_io import parse_schema_columns


def telemetry(n, scenario, scale=1):
    values = np.zeros((n, len(COLUMNS)))
    values[:, 0] = np.arange(1, n + 1) / 10
    active = "payload_z" if scenario == "crane" else "x"
    values[:, INDEX[active]] = values[:, 0] * scale
    return values


class SchemaTests(unittest.TestCase):
    def test_schema(self):
        self.assertEqual(list(COLUMNS), parse_schema_columns()[0])
        self.assertEqual(steps(2.6), 26)
        for value in (0, 8.1, float("nan")):
            with self.assertRaises(ValueError):
                steps(value)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires forecasting dependencies")
class ForecastTests(unittest.TestCase):
    def test_no_target_mixing_and_gradients(self):
        import torch
        from forecasting.model import AttentionGRU

        torch.manual_seed(3)
        model = AttentionGRU(2, 1, 8, 10)
        x = torch.randn(3, 50, 3)
        y = model(x)
        changed = x.clone()
        changed[:, :, 1] += 2
        torch.testing.assert_close(model(changed)[:, :, 0], y[:, :, 0])
        y.square().mean().backward()
        for param in model.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
        self.assertGreater(model.attention[0].weight.grad.abs().sum().item(), 0)

    def test_window_and_idle_rules(self):
        from forecasting.dataset import Run, Windows, validate

        values = telemetry(62, "crane")
        run = Run(Path("crane_a.csv"), values)
        ds = Windows([run, run], SCENARIOS["crane"], 10, filter_idle=True)
        self.assertEqual(len(ds), 6)
        x, y = ds[0]
        self.assertAlmostEqual(x[-1, 9].item(), 5.0, places=5)
        self.assertAlmostEqual(y[0, 9].item(), 5.1, places=5)
        self.assertAlmostEqual(ds[3][0][0, 9].item(), 0.1, places=5)
        tail = Windows([run], SCENARIOS["crane"], 12, include_tail=True)
        _, future = tail[-1]
        self.assertEqual(len(tail), 3)
        self.assertAlmostEqual(future[9, 9].item(), 6.2, places=5)
        self.assertTrue(future[10:].isnan().all())
        with self.assertRaises(ValueError):
            Windows([run], SCENARIOS["trailer"], 10, filter_idle=True)
        for invalid in (values[:, :26], np.delete(values, 5, axis=0), values * np.nan):
            with self.assertRaises(ValueError):
                validate(invalid)

    def test_end_to_end(self):
        from forecasting.train import TrainConfig, fit
        from forecasting.evaluate import evaluate

        for name, spec in SCENARIOS.items():
            with self.subTest(scenario=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                for i, scale in enumerate((1, 1, 2, 3)):
                    values = telemetry(132, name, scale)
                    np.savetxt(root / f"{name}_{i}.csv", values, delimiter=",",
                               header=",".join(COLUMNS), comments="")
                out = root / "run"
                fit(name, root, out, TrainConfig(epochs=1, hidden=4), 80, "cpu")
                predictor = VISORPredictor(out / "model.pt", "cpu")
                # Only the first unique CSV should contribute to normalization.
                self.assertAlmostEqual(predictor.mean.max().item(), 6.65, places=4)
                self.assertEqual(len(predictor.residuals), 73)
                self.assertEqual(np.isfinite(predictor.residuals[:, -1, 0]).sum(), 3)
                for h in (1, 2.6, 5, 8):
                    result = predictor.predict(values[:50], h)
                    n = steps(h)
                    self.assertEqual(result["pred_pose"].shape, (n, 6))
                    self.assertEqual(result["pred_aux"].shape, (n, len(spec.aux)))
                    self.assertEqual(result["uncertainty_radius"].shape, (n,))
                    self.assertTrue((result["uncertainty_radius"] >= 0).all())
                    for j, key in enumerate(spec.aux):
                        if key in {"motor_current", "hoist_current", "hoist_tension"}:
                            self.assertGreaterEqual(result["pred_aux"][:, j].min(), 0)
                    self.assertTrue(0 <= result["limit_breach_prob"] <= 1)
                    self.assertGreater(result["inference_ms"], 0)
                with self.assertRaises(ValueError):
                    predictor.predict(values[:50, :26])
                evaluate(out)
                self.assertTrue((out / "metrics.csv").is_file())
                report = json.loads((out / "training.json").read_text())
                self.assertEqual(len(report["duplicates"]), 1)
                self.assertEqual(report["runs"]["test"], [str(root / f"{name}_3.csv")])
