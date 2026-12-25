"""CPU tests for the H64 preflight and frozen reference checks."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
from qwen_h64_gate import read_requests
from qwen_h64_replay_check import paired
import serve_qwen_h64 as server
import numpy as np


class H64GateTests(unittest.TestCase):
    def test_local_default_changes_only_the_profile(self):
        primary = server.serve_command("engine", "model", server.FREQUENCY, 0)
        control = server.serve_command("engine", "model", server.CONTROL, 0)
        i = primary.index("--expert-profile") + 1
        self.assertEqual(primary[i], str(server.FREQUENCY))
        self.assertEqual(control[i], str(server.CONTROL))
        self.assertEqual([j for j, pair in enumerate(zip(primary, control, strict=True))
                          if pair[0] != pair[1]], [i])

    def test_paired_rate_direction_and_incomplete_blocks(self):
        np.testing.assert_allclose(paired(np.tile([110, 100], (8, 1))), [10, 10])
        with self.assertRaises(ValueError):
            paired(np.ones((7, 2)))
        with self.assertRaises(ValueError):
            paired(np.zeros((8, 2)))

    def parse(self, data):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "raw.out"
            p.write_text(data)
            return read_requests(p)

    def test_explicit_error_cannot_look_like_a_completed_reply(self):
        self.assertEqual(self.parse("READY 1024 stop\nERR verify: missing pick\n"),
                         ([], ["ERR verify: missing pick"]))
        with self.assertRaisesRegex(ValueError, "Unfinished"):
            self.parse("T 0\nERR failure\n")

    def test_malformed_done_and_partial_results(self):
        good = "T 995\nDONE 1 128 1120.0 10.1 length 0 0 0 0 0 0 0 0.0 128 0 1\n"
        self.assertEqual(self.parse(good * 2), ([[995], [995]], []))
        for bad in (good.replace("DONE 1 ", "DONE 2 "), good.replace("length", "stop"),
                    good.replace("length 0", "length 1"), good.replace("128 0 1", "128 0 2"),
                    good.replace("128 0 1", "128 1 1"), good.replace("10.1", "0.0")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.parse(bad)
