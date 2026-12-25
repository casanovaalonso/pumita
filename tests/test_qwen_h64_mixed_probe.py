import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
import qwen_h64_mixed_probe as m


class MixedTests(unittest.TestCase):
    def test_packed_codes_rounding_and_zero(self):
        x = np.zeros((2, 64), np.float32)
        x[0, :6] = [-8, 7, -1.5, 1.5, .5, -.5]
        raw = m.oracle(x)
        self.assertEqual(raw.shape, (2, 34))
        self.assertEqual(raw[0, :5].tolist(), [0, 60, 240, 166, 136])
        np.testing.assert_array_equal(m.unpack(raw), np.rint(x))
        m.self_test(m.oracle)
        raw[0, :2] = 0
        with self.assertRaises(ValueError):
            m.unpack(raw)

    def test_exact_cost_and_equal_allocation(self):
        self.assertEqual(m.budget(96), dict(extra_bytes=1006632960, expert_bytes=10066329600, bpw=2.5))
        self.assertEqual(m.budget(192)["bpw"], 2.75)
        self.assertEqual(m.budget(256)["extra_bytes"], 2684354560)
        counts = [8192]*256
        counts[-1] += 1
        counts[0] -= 1
        rank = m.rank(counts)
        self.assertEqual(rank[255], 0)
        self.assertEqual(rank[1], 1)
        masks = m.policies(rank, [96,192], 9070, 2)
        for k in (96,192):
            self.assertEqual(masks[f"top_{k}"].sum(), k)
            self.assertEqual(masks[f"random_{k}_1"].sum(), k)
        counts[1] = True
        with self.assertRaises(ValueError):
            m.rank(counts)
        for bad in (-1,257,False):
            with self.assertRaises(ValueError):
                m.budget(bad)

    def test_routing_is_per_expert_not_per_slot(self):
        # Both experts have a down row of 64 ones. Only expert zero needs repair.
        gate = np.ones((64,1), dtype="f")
        ref = gate, gate, gate.T
        candidate = gate, gate, gate.T*0
        pairs = [(ref,candidate),(ref,ref)]
        ids = np.array([[0,1],[1,0]])
        weights = np.array([[.25,.75],[.75,.25]])
        masks = {"base": np.array([False,False]), "mix": np.array([True,False])}
        report = m.trial(np.ones((2,1),"f"), ids, weights, masks, pairs.__getitem__, m.oracle, {})
        self.assertAlmostEqual(report["metrics"]["base"]["relative_l2"], .25)
        self.assertEqual(report["metrics"]["mix"]["premium_hits"], 2)
        self.assertLess(report["metrics"]["mix"]["relative_l2"], .001)
