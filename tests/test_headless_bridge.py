"""Live `--bridge stp --headless-bridge` physics server against a local fake STP (UDP on ephemeral ports)."""

import json
import socket
import subprocess
import threading
import time
import unittest

import numpy as np

import _common as c


def run_server(scenario="crane", steps=60, extra=(), plan=(), on_hello=None):
    """
    Run the server as a subprocess. ``plan``: [(wall_delay_s, command_dict)] sent to its command port;
    ``on_hello``: command sent as soon as a ``hello`` datagram arrives. Returns (frames, datagrams, stdout, rc).
    """
    frames_port, cmd_port = c.free_udp_port(), c.free_udp_port()
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", frames_port))
    rx.settimeout(0.1)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    got, stop = [], threading.Event()

    def listen():
        while not stop.is_set():
            try:
                data, _ = rx.recvfrom(65535)
            except socket.timeout:
                continue
            msg = json.loads(data)
            got.append(msg)
            if msg.get("type") == "hello" and on_hello is not None:
                tx.sendto(json.dumps(on_hello).encode(), ("127.0.0.1", cmd_port))

    th = threading.Thread(target=listen, daemon=True)
    th.start()
    p = subprocess.Popen([c.PY, "visor.py", "--scenario", scenario, "--bridge", "stp", "--headless-bridge",
                          "--steps", str(steps), "--stp-port", str(frames_port), "--stp-cmd-port", str(cmd_port),
                          *extra], cwd=c.REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    t0 = time.perf_counter()
    try:
        for delay, msg in plan:
            time.sleep(max(0.0, delay - (time.perf_counter() - t0)))
            tx.sendto(json.dumps(msg).encode(), ("127.0.0.1", cmd_port))
        out, _ = p.communicate(timeout=180)
    finally:
        if p.poll() is None:
            p.kill()
        stop.set()
        th.join()
        rx.close()
        tx.close()
    return [m for m in got if m.get("type") == "frame"], got, out, p.returncode


class CraneStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames, _, cls.out, cls.rc = run_server("crane", 60, ["--auto-demo"])
        cls.ex = c.load_example("stp_frame_packet")

    def test_frame_count_and_sequence(self):
        self.assertEqual(self.rc, 0, self.out)
        self.assertEqual([f["seq"] for f in self.frames], list(range(61)))  # t = 0 frame + 60 steps
        self.assertAlmostEqual(self.frames[-1]["sim_time_s"], 1.2, places=6)
        self.assertTrue(all(f["frame"] == "UE_LH_CM_ZUP" for f in self.frames))

    def test_structure_matches_example_verbatim(self):
        for f in self.frames:
            self.assertEqual(c.shape(f), c.shape(self.ex))

    def test_poses_cable_and_overlays(self):
        f = self.frames[-1]
        for eid, e in f["entities"].items():
            self.assertGreater(np.linalg.norm(e["pos_cm"]), 1.0, eid)
            self.assertAlmostEqual(float(np.linalg.norm(e["quat_xyzw"])), 1.0, places=3)
        ce = np.array(f["articulations"]["crane"]["cable_endpoints_cm"])
        self.assertGreater(np.linalg.norm(ce[0] - ce[1]), 50.0)
        self.assertGreater(ce[0][2], ce[1][2])  # boom tip above hook
        ov = f["overlays"]
        self.assertIn("payload_0", ov["ghosts"])
        self.assertGreater(ov["sway_cone"]["half_angle_deg"], 0.0)
        self.assertIn(ov["drop_reticle"]["bed_fit_status"], ("GREEN", "AMBER", "RED"))
        self.assertGreater(f["entities"]["payload_0"]["pos_cm"][1], 0.0)  # staged at ENU y<0 -> UE y>0


class OtherScenarios(unittest.TestCase):
    def test_trailer(self):
        frames, _, out, rc = run_server("trailer", 100, ["--auto-demo"])
        self.assertEqual(rc, 0, out)
        f = frames[-1]
        self.assertEqual(list(f["entities"]), ["rover_0", "trailer_0"])
        self.assertEqual(list(f["articulations"]["trailer"]), ["hitch_yaw_deg", "hitch_pitch_deg"])
        self.assertEqual(list(f["overlays"]["dock_gate"]),
                         ["status", "pred_lat_err_cm", "pred_yaw_err_deg", "gap_cm", "lat_err_cm",
                          "yaw_err_deg", "docked"])
        self.assertEqual(sorted(f["overlays"]["ghosts"]), ["rover_0", "trailer_0"])

    def test_wander(self):
        frames, _, out, rc = run_server("wander", 50)
        self.assertEqual(rc, 0, out)
        f = frames[-1]
        self.assertEqual(sorted(f["entities"]), ["rover_0", "rover_1", "rover_2"])
        self.assertEqual(f["articulations"], {})
        self.assertEqual(sorted(f["overlays"]["ghosts"]), ["rover_0", "rover_1", "rover_2"])


class LinkBehaviour(unittest.TestCase):
    def test_rate_20hz(self):
        frames, _, out, rc = run_server("crane", 100, ["--stp-rate-hz", "20"])
        self.assertEqual(rc, 0, out)
        ts = [f["sim_time_s"] for f in frames[1:]]
        self.assertTrue(18.0 <= (len(ts) - 1) / (ts[-1] - ts[0]) <= 22.0)

    def test_reverse_commands_move_boom_and_set_mode(self):
        frames, _, out, rc = run_server("crane", 100, plan=[
            (0.4, {"crane_cmd": {"slew": 0.30, "luff": 0.0, "hoist": 0.0}}),
            (0.6, {"mode": "BASELINE", "latency_s": 4.0})])
        self.assertEqual(rc, 0, out)
        y0 = frames[5]["articulations"]["crane"]["boom_yaw_deg"]
        y1 = frames[-1]["articulations"]["crane"]["boom_yaw_deg"]
        self.assertGreater(abs(y1 - y0), 0.3)
        self.assertEqual((frames[0]["mode"], frames[-1]["mode"], frames[-1]["latency_s"]), ("VISOR", "BASELINE", 4.0))
        self.assertNotIn("commands_received=0", out)

    def test_terrain_ready_handshake(self):
        frames, got, out, rc = run_server("crane", 30, ["--stp-wait-terrain"], on_hello={"terrain_ready": True})
        self.assertEqual(rc, 0, out)
        self.assertEqual(got[0]["type"], "hello")
        self.assertEqual(got[0]["manifest"], "crane_manifest.json")
        self.assertEqual(len(frames), 31)
        self.assertIn("terrain_ready received", out)

    def test_default_never_waits_for_stp(self):
        t0 = time.time()
        r = c.run_visor("--scenario", "crane", "--bridge", "stp", "--headless-bridge", "--steps", "20",
                        "--stp-port", c.free_udp_port(), "--stp-cmd-port", c.free_udp_port())
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertLess(time.time() - t0, 30)

    def test_headless_bridge_requires_stp_bridge(self):
        r = c.run_visor("--headless-bridge")
        self.assertEqual(r.returncode, 2)
        self.assertIn("requires --bridge stp", r.stderr)


if __name__ == "__main__":
    unittest.main()
