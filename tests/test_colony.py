"""Scenario C (colony) headless smoke, SCHEMA parity, boulder clear, STP export + UDP loopback."""

from __future__ import annotations

import contextlib
import io
import json
import socket
import tempfile
import unittest
from pathlib import Path

import numpy as np

import _common as c
from visor_modules.config import ROLLOUT_COLUMNS, SCENARIOS, TRIAL_COLUMNS
from visor_modules.logging_io import parse_schema_columns
from visor_modules.mujoco_sim.capture import run_headless_smoke
from visor_modules.mujoco_sim.controller import VisorSim
from visor_modules.mujoco_sim.stp_sync import FramePacketBuilder
from visor_modules.state import OperatorInput, SimSettings


def _free_qvel_max(sim: VisorSim) -> float:
    mx = 0.0
    for j in range(sim.model.njnt):
        if int(sim.model.jnt_type[j]) == 0:  # free joint
            adr = int(sim.model.jnt_dofadr[j])
            mx = max(mx, float(np.abs(sim.data.qvel[adr:adr + 6]).max()))
    return mx


class ColonySmoke(unittest.TestCase):
    def test_alias_swarm_resolves_to_colony(self):
        s = SimSettings(scenario="swarm", texture=False)
        self.assertEqual(s.scenario, "colony")

    def test_headless_smoke_finite_and_gravity(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = run_headless_smoke(
                SimSettings(scenario="colony", auto_demo=True, texture=False, colony_phase=1),
                400, record=False, log_trial=False)
        out = buf.getvalue()
        self.assertEqual(rc, 0, out)
        self.assertIn("finite=OK", out)
        self.assertIn("(0.0, 0.0, -1.62)", out)
        self.assertNotIn("FAIL", out)

    def test_startup_free_qvel_below_threshold(self):
        for phase in (1, 5, 6):
            with self.subTest(phase=phase):
                sim = VisorSim(SimSettings(scenario="colony", auto_demo=True, texture=False,
                                           colony_phase=phase))
                self.addCleanup(sim.close)
                mx = 0.0
                op = OperatorInput()
                while sim.time < 1.0:
                    sim.step_frame(op)
                    mx = max(mx, _free_qvel_max(sim))
                    self.assertTrue(np.all(np.isfinite(sim.data.qpos)))
                    self.assertTrue(np.all(np.isfinite(sim.data.qvel)))
                self.assertLess(mx, 1.5, f"phase {phase} free |qvel|={mx}")

    def test_schema_columns_include_colony(self):
        roll, trial = parse_schema_columns()
        self.assertEqual((len(roll), roll), (43, ROLLOUT_COLUMNS))
        self.assertEqual((len(trial), trial), (10, TRIAL_COLUMNS))
        sim = VisorSim(SimSettings(scenario="colony", texture=False, auto_demo=True))
        self.addCleanup(sim.close)
        for _ in range(10):
            sim.step_frame(OperatorInput())
        self.assertEqual(list(sim.telemetry_row()), ROLLOUT_COLUMNS)
        sim.start_trial()
        self.assertEqual(list(sim.trial.row()), TRIAL_COLUMNS)
        sim.trial = None

    def test_boulder_clears_pad_in_auto_demo(self):
        """Phase-2 staging + push: monolith footprint clears the Habitat B pad ring."""
        sim = VisorSim(SimSettings(scenario="colony", auto_demo=True, texture=False, colony_phase=2))
        self.addCleanup(sim.close)
        op = OperatorInput()
        while sim.time < 90.0 and sim.colony.phase == 2 and not sim.colony.complete:
            sim.step_frame(op)
            self.assertTrue(np.all(np.isfinite(sim.data.qpos)))
        self.assertGreater(sim.colony.boulder_clear_dist(), 0.0,
                           f"clear={sim.colony.boulder_clear_dist():+.3f}")
        self.assertTrue(sim.colony.flags["pad_clear"])


class ColonyStp(unittest.TestCase):
    def test_export_colony_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            r = c.run_visor("--scenario", "colony", "--export-stp-manifest", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            dem = out / "colony_dem.npy"
            man = out / "colony_manifest.json"
            self.assertTrue(dem.exists())
            self.assertTrue(man.exists())
            raw = json.loads(man.read_text(encoding="utf-8"))
            ents = list(raw["kinematic_entities"])
            for need in ("scout_1", "push_1", "push_4", "tug_1", "svc_1", "boulder_0", "truss_0",
                         "cable_head", "cable_plug"):
                self.assertIn(need, ents)
            elev = np.load(dem)
            self.assertEqual(elev.dtype, np.float32)
            self.assertTrue(np.isfinite(elev).all())

    def test_export_all_includes_colony(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            r = c.run_visor("--scenario", "all", "--export-stp-manifest", str(out))
            self.assertEqual(r.returncode, 0, r.stderr)
            for s in SCENARIOS:
                self.assertTrue((out / f"{s}_dem.npy").exists(), s)
                self.assertTrue((out / f"{s}_manifest.json").exists(), s)

    def test_stp_frame_packet_and_udp_loopback(self):
        sim = VisorSim(SimSettings(scenario="colony", auto_demo=True, texture=False, bridge="stp"))
        self.addCleanup(sim.close)
        for _ in range(5):
            sim.step_frame(OperatorInput())
        builder = FramePacketBuilder(sim)
        pkt = builder.build()
        d = pkt.to_dict()
        self.assertEqual(d["scenario"], "colony")
        self.assertIn("scout_1", d["entities"])
        self.assertIn("boulder_0", d["entities"])
        self.assertIn("truss_0", d["entities"])
        self.assertIn("cable_head", d["entities"])
        self.assertIn("cable_plug", d["entities"])
        self.assertIn("colony", d["articulations"])
        self.assertIn("mission", d["overlays"])

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(sock.close)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.settimeout(1.0)
        payload = json.dumps(d).encode("utf-8")
        sock.sendto(payload, ("127.0.0.1", port))
        data, _addr = sock.recvfrom(65535)
        back = json.loads(data.decode("utf-8"))
        self.assertEqual(back["scenario"], "colony")
        self.assertEqual(set(back["entities"]), set(d["entities"]))


if __name__ == "__main__":
    unittest.main()
