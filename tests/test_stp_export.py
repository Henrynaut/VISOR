"""--export-stp-manifest, SHA-256 pinning, and loading an exported DEM back into MuJoCo's hfield."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

import _common as c
from visor_modules.bridges.stp_bridge import SceneManifest, sha256_file, verify_dem_sha256


class ExportManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name)
        r = c.run_visor("--scenario", "all", "--export-stp-manifest", cls.out)
        cls.rc, cls.stderr = r.returncode, r.stderr
        cls.example = c.load_example("stp_scene_manifest")

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_export_exit_code(self):
        self.assertEqual(self.rc, 0, self.stderr)
        for s in ("wander", "trailer", "crane"):
            self.assertTrue((self.out / f"{s}_dem.npy").exists())
            self.assertTrue((self.out / f"{s}_manifest.json").exists())

    def test_dem_hash_dtype_and_range(self):
        for s in ("wander", "trailer", "crane"):
            with self.subTest(s):
                man = SceneManifest.from_json_file(self.out / f"{s}_manifest.json")
                dem = np.load(self.out / f"{s}_dem.npy")
                self.assertEqual((dem.dtype, dem.shape), (np.float32, (man.dem.rows, man.dem.cols)))
                self.assertTrue(np.isfinite(dem).all())
                self.assertGreaterEqual(dem.min(), 0.0)
                self.assertLessEqual(dem.max(), 2.4 + 1e-6)
                self.assertTrue(verify_dem_sha256(self.out / man.dem.file, man.dem.sha256))
                self.assertEqual(sha256_file(self.out / man.dem.file), man.dem.sha256)

    def test_key_structure_matches_example(self):
        by_shape = {col["shape"]: list(col) for col in self.example["static_colliders"]}
        ent_keys = list(next(iter(self.example["kinematic_entities"].values())))
        for s in ("wander", "trailer", "crane"):
            with self.subTest(s):
                raw = json.loads((self.out / f"{s}_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(list(raw), list(self.example))
                self.assertEqual(list(raw["dem"]), list(self.example["dem"]))
                self.assertEqual(raw["gravity_mps2"], [0.0, 0.0, -1.62])
                for col in raw["static_colliders"]:
                    self.assertEqual(list(col), by_shape[col["shape"]], col["id"])
                for ent in raw["kinematic_entities"].values():
                    self.assertEqual(list(ent), ent_keys)

    def test_scenario_contents(self):
        def ids(s):
            raw = json.loads((self.out / f"{s}_manifest.json").read_text(encoding="utf-8"))
            return raw, {col["id"] for col in raw["static_colliders"]}
        raw, i = ids("crane")
        self.assertTrue({"lander_deck", "crane_pedestal", "stage_deck"} <= i)
        self.assertEqual(list(raw["kinematic_entities"]), ["carrier_0", "crane_0", "payload_0", "hook_0"])
        raw, i = ids("trailer")
        self.assertIn("hab_hub", i)
        self.assertEqual(sum(col["shape"] == "berm_segment" for col in raw["static_colliders"]), 2)
        self.assertEqual(list(raw["kinematic_entities"]), ["rover_0", "trailer_0"])
        raw, _ = ids("wander")
        self.assertEqual(list(raw["kinematic_entities"]), ["rover_0", "rover_1", "rover_2"])

    def test_scenario_all_requires_export(self):
        self.assertEqual(c.run_visor("--scenario", "all", "--headless-smoke", "10").returncode, 2)


class ExternalDem(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls._tmp.name)
        r = c.run_visor("--scenario", "all", "--export-stp-manifest", cls.out)
        assert r.returncode == 0, r.stderr

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_exported_dem_loads_identically_into_hfield(self):
        from visor_modules.mujoco_sim.controller import VisorSim
        from visor_modules.state import SimSettings
        for s in ("wander", "crane"):
            with self.subTest(s):
                a = VisorSim(SimSettings(scenario=s, texture=False))
                b = VisorSim(SimSettings(scenario=s, texture=False, dem_manifest=str(self.out / f"{s}_manifest.json")))
                self.addCleanup(a.close)
                self.addCleanup(b.close)
                err = float(np.abs(np.array(a.model.hfield_data) - np.array(b.model.hfield_data)).max())
                self.assertLess(err, 1e-6)

    def test_tampered_dem_rejected(self):
        from visor_modules.mujoco_sim.terrain import load_external_dem
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            (t / "crane_manifest.json").write_bytes((self.out / "crane_manifest.json").read_bytes())
            raw = bytearray((self.out / "crane_dem.npy").read_bytes())
            raw[-1] ^= 0xFF
            (t / "crane_dem.npy").write_bytes(bytes(raw))
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_external_dem(t / "crane_manifest.json")


if __name__ == "__main__":
    unittest.main()
