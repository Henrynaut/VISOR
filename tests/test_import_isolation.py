"""Core modules must never import mujoco / glfw (so Space Teams PRO tools can reuse them)."""

import subprocess
import unittest

import _common as c

CORE = ["config", "state", "dynamics", "comms", "affordances", "logging_io", "bridges.stp_bridge"]


class ImportIsolation(unittest.TestCase):
    def test_core_modules_do_not_import_mujoco_or_glfw(self):
        code = ("import sys, importlib\n"
                + "".join(f"importlib.import_module('visor_modules.{m}')\n" for m in CORE)
                + "bad = [k for k in sys.modules if k.split('.')[0] in ('mujoco', 'glfw')]\n"
                  "assert not bad, bad\nprint('isolated')")
        r = subprocess.run([c.PY, "-c", code], cwd=c.REPO, capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("isolated", r.stdout)

    def test_no_mujoco_imports_outside_mujoco_sim(self):
        import re
        pat = re.compile(r"^\s*(import|from)\s+(mujoco|glfw)\b", re.M)
        for f in (c.REPO / "visor_modules").rglob("*.py"):
            if "mujoco_sim" in f.parts:
                continue
            self.assertIsNone(pat.search(f.read_text(encoding="utf-8")), f)


if __name__ == "__main__":
    unittest.main()
