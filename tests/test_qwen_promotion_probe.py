import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
from qwen_promotion_probe import choose, measure


class ProbeTest(unittest.TestCase):
    def test_select_different_and_deterministic(self):
        rows = [dict(expert=e, count=n, score=s) for e, n, s in
                [(3, 5, 1), (0, 0, 0), (1, 21, 100), (2, 100, 34)]]
        self.assertEqual(choose(rows), [1, 2])
        rows[-1]["count"] = 16
        self.assertEqual(choose(rows[::-1]), [1, 2])

    def test_weighted_outputs(self):
        x = np.eye(2, dtype="f")
        ones = np.ones((2,2), dtype="f")
        ref = (ones, ones, ones)
        y = measure(x, np.array([.5, 1.]), ref, (ones, ones, ones*.5), ref)
        self.assertAlmostEqual(y["h64_relative_l2"], .5)
        self.assertEqual(y["q4k_relative_l2"], 0)
        self.assertEqual(y["squared_error_reduction"], 1.)
