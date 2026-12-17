"""Regression: physics smoke on all scenarios, SCHEMA.md compliance, bridge-off vs STP dry-run parity.

Runs in-process and never records rollouts / trial rows, so nothing is written to ``data/``.
"""

import contextlib
import io
import unittest

import numpy as np

import _common as c
from visor_modules.config import ROLLOUT_COLUMNS, TRIAL_COLUMNS
from visor_modules.logging_io import parse_schema_columns
from visor_modules.mujoco_sim.capture import run_headless_smoke
from visor_modules.mujoco_sim.controller import VisorSim
from visor_modules.state import OperatorInput, SimSettings

SCENARIOS = ("wander", "trailer", "crane")


def settings(s, **kw):
    return SimSettings(scenario=s, auto_demo=True, texture=False, **kw)


class Smoke(unittest.TestCase):
    def test_headless_smoke_passes_with_lunar_gravity_and_grounded_imu(self):
        for s in SCENARIOS:
            with self.subTest(s):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = run_headless_smoke(settings(s), 1000, record=False, log_trial=False)
                out = buf.getvalue()
                self.assertEqual(rc, 0, out)
                self.assertIn("finite=OK", out)
                self.assertIn("(0.0, 0.0, -1.62)", out)
                self.assertNotIn("FAIL", out)

    def test_schema_columns(self):
        roll, trial = parse_schema_columns()
        self.assertEqual((len(roll), roll), (43, ROLLOUT_COLUMNS))
        self.assertEqual((len(trial), trial), (10, TRIAL_COLUMNS))
        for s in SCENARIOS:
            sim = VisorSim(settings(s))
            self.addCleanup(sim.close)
            for _ in range(10):
                sim.step_frame(OperatorInput())
            self.assertEqual(list(sim.telemetry_row()), ROLLOUT_COLUMNS, s)
            sim.start_trial()
            self.assertEqual(list(sim.trial.row()), TRIAL_COLUMNS, s)
            sim.trial = None  # discard: never append to data/trials/trials.csv

    def test_imu_grounded_at_rest_value(self):
        for s in SCENARIOS:
            sim = VisorSim(settings(s))
            self.addCleanup(sim.close)
            while sim.time < 0.1 - 1e-9:
                sim.step_frame(OperatorInput())
            self.assertAlmostEqual(sim.telemetry_row()["imu_az"], 1.62, delta=0.25, msg=s)

    def test_stp_dry_run_leaves_physics_and_telemetry_unchanged(self):
        for s in SCENARIOS:
            with self.subTest(s):
                rows = {}
                for bridge in ("none", "stp"):
                    sim = VisorSim(settings(s, bridge=bridge))
                    self.addCleanup(sim.close)
                    rows[bridge] = []
                    for i in range(300):
                        sim.step_frame(OperatorInput())
                        if (i + 1) % 5 == 0:
                            rows[bridge].append([sim.telemetry_row()[k] for k in ROLLOUT_COLUMNS])
                    self.assertEqual(sim.stp_stream, bridge == "stp")
                a, b = np.array(rows["none"]), np.array(rows["stp"])
                self.assertTrue(np.isfinite(a).all())
                np.testing.assert_array_equal(a, b)


if __name__ == "__main__":
    unittest.main()
