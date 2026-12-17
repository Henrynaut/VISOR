"""STP bridge: transforms, wire-contract examples, dry-run + in-process UDP (no MuJoCo, no network peers)."""

import json
import math
import socket
import time
import unittest

import numpy as np

import _common as c
from visor_modules.bridges.stp_bridge import (
    CMD_LIMITS, STPBridge, STPFramePacket, parse_command_packet,
    ue_cm_to_visor_pos, ue_xyzw_to_visor_quat_wxyz, visor_pos_to_ue_cm, visor_quat_wxyz_to_ue_xyzw,
)

S = np.diag([1.0, -1.0, 1.0])


def mat_wxyz(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_xyzw(q):
    return mat_wxyz((q[3], q[0], q[1], q[2]))


def axis_quat(axis, ang):
    return np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * np.asarray(axis, float)])


class Transforms(unittest.TestCase):
    def test_round_trips_and_reflection_identity(self):
        rng = np.random.default_rng(0)
        for _ in range(2000):
            p, off = rng.uniform(-60, 60, 3), rng.uniform(-1e5, 1e5, 3)
            self.assertLess(np.abs(ue_cm_to_visor_pos(visor_pos_to_ue_cm(p, off), off) - p).max(), 1e-6)
            q = rng.normal(size=4)
            q /= np.linalg.norm(q)
            qu = visor_quat_wxyz_to_ue_xyzw(q)
            self.assertLess(np.abs(ue_xyzw_to_visor_quat_wxyz(qu) - q).max(), 1e-6)
            np.testing.assert_allclose(mat_xyzw(qu), S @ mat_wxyz(q) @ S, atol=1e-9)

    def test_known_values(self):
        np.testing.assert_allclose(visor_pos_to_ue_cm([1, 2, 3]), [100, -200, 300])
        np.testing.assert_allclose(visor_pos_to_ue_cm([1, 2, 3], (10, 20, 30)), [110, -180, 330])

    def test_canonical_90_degree_rotations(self):
        cases = {  # axis, ENU vector, expected UE-frame result
            "yaw": ((0, 0, 1), [1, 0, 0], [0, -1, 0]),
            "pitch": ((0, 1, 0), [1, 0, 0], [0, 0, -1]),
            "roll": ((1, 0, 0), [0, 1, 0], [0, 0, 1]),
        }
        for name, (axis, v, want) in cases.items():
            with self.subTest(name):
                q = axis_quat(axis, math.pi / 2)
                got = mat_xyzw(visor_quat_wxyz_to_ue_xyzw(q)) @ (S @ np.array(v, float))
                np.testing.assert_allclose(got, want, atol=1e-12)
                np.testing.assert_allclose(got, S @ (mat_wxyz(q) @ np.array(v, float)), atol=1e-12)


class SchemaExamples(unittest.TestCase):
    def test_old_loose_files_removed(self):
        for old in ("framePacket.json", "scenario_manifest.json"):
            self.assertFalse((c.REPO / "visor_modules/bridges" / old).exists(), old)

    def test_examples_parse(self):
        for n in ("stp_frame_packet", "stp_scene_manifest", "stp_command_packet"):
            self.assertIsInstance(c.load_example(n), dict)

    def test_frame_example_round_trips_through_dataclass(self):
        ex = c.load_example("stp_frame_packet")
        self.assertEqual(json.loads(STPFramePacket.from_dict(ex).to_json()), ex)
        self.assertEqual(ex["frame"], "UE_LH_CM_ZUP")


class DryRunAndCommands(unittest.TestCase):
    def test_dry_run_logs_serialized_frames_and_rejects_non_finite(self):
        br = STPBridge()
        self.assertTrue(br.dry_run)
        pkt = STPFramePacket.from_dict(c.load_example("stp_frame_packet"))
        br.publish_frame(pkt)
        self.assertEqual((br.sent_log[-1]["seq"], br.frames_sent), (pkt.seq, 1))
        br.publish_frame(STPFramePacket(seq=1, sim_time_s=float("nan")))
        self.assertEqual((br.send_errors, br.frames_sent), (1, 1))

    def test_injected_command_example(self):
        br = STPBridge()
        br.inject_command(c.load_example("stp_command_packet"))
        cmds = br.poll_commands(0.0)
        self.assertEqual([x["type"] for x in cmds], ["cmd_vel", "crane_cmd", "mode", "set_latency"])
        self.assertTrue(br.terrain_ready)

    def test_commands_clamped_and_sanitized(self):
        cmds, _ = parse_command_packet({"cmd_vel": {"v": 99, "w": float("nan")},
                                        "crane_cmd": {"slew": -9, "hoist": 9}})
        self.assertEqual(cmds[0]["v"], CMD_LIMITS["v"])
        self.assertEqual(cmds[0]["w"], 0.0)
        self.assertEqual(cmds[1]["slew"], -CMD_LIMITS["slew"])
        self.assertEqual(cmds[1]["hoist"], CMD_LIMITS["hoist"])

    def test_wait_for_terrain_ready_does_not_block_in_dry_run(self):
        t0 = time.perf_counter()
        self.assertFalse(STPBridge().wait_for_terrain_ready(timeout_s=5.0))
        self.assertLess(time.perf_counter() - t0, 1.0)


class UdpRoundTrip(unittest.TestCase):
    def setUp(self):
        self.fake = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.fake.bind(("127.0.0.1", 0))
        self.fake.settimeout(2.0)
        self.addCleanup(self.fake.close)

    def test_frame_and_command_round_trip(self):
        br = STPBridge(host="127.0.0.1", port=self.fake.getsockname()[1], cmd_port=0)
        self.addCleanup(br.close)
        ex = c.load_example("stp_frame_packet")
        br.publish_frame(STPFramePacket.from_dict(ex))
        data, _ = self.fake.recvfrom(65535)
        self.assertEqual(json.loads(data), ex)
        self.fake.sendto(json.dumps(c.load_example("stp_command_packet")).encode(), ("127.0.0.1", br.cmd_port))
        time.sleep(0.1)
        self.assertEqual(len(br.poll_commands(0.0)), 4)
        self.assertTrue(br.terrain_ready)
        self.fake.sendto(b"not json", ("127.0.0.1", br.cmd_port))
        time.sleep(0.05)
        t0 = time.perf_counter()
        self.assertEqual(br.poll_commands(0.1), [])
        self.assertLess(time.perf_counter() - t0, 0.05)  # non-blocking

    def test_commands_from_other_hosts_rejected(self):
        br = STPBridge(host="192.0.2.1", port=15000, cmd_port=0)  # remote STP host: loopback sender is foreign
        self.addCleanup(br.close)
        self.fake.sendto(json.dumps({"cmd_vel": {"v": 0.5, "w": 0}}).encode(), ("127.0.0.1", br.cmd_port))
        time.sleep(0.1)
        self.assertEqual(br.poll_commands(0.0), [])
        self.assertEqual(br.rejected_datagrams, 1)

    def test_close_releases_sockets(self):
        br = STPBridge(host="127.0.0.1", port=1, cmd_port=0)
        br.close()
        self.assertTrue(br.dry_run)


if __name__ == "__main__":
    unittest.main()
