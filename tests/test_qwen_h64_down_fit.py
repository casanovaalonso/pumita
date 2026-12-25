import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
from qwen_h64_down_fit import fit_gain, rescale


class ScaleTests(unittest.TestCase):
    def test_exact_gain_and_degenerate_cases(self):
        y = np.array([3, 4], "f")
        self.assertEqual(fit_gain(y*2, y), 2)
        for a,b in [(y, y*0), (y,-y), (y[:0],y[:0])]:
            self.assertEqual(fit_gain(a,b), 1)
        with self.assertRaises(ValueError):
            fit_gain(y,y*np.nan)

    def test_rounding_and_range(self):
        b = np.arange(36, dtype="u1").reshape(2,18)
        b[:, :2].view("<f2")[:,0] = [1.,2.]
        old = b.copy()
        q, ok = rescale(b, 1.0008)
        self.assertTrue(ok)
        np.testing.assert_array_equal(q[:, :2].view("<f2")[:,0], np.array([1.0008,2.0016], "<f2"))
        np.testing.assert_array_equal(b, old)
        np.testing.assert_array_equal(q[:, 2:], old[:, 2:])
        for factor in [1e-10, 1240, 1e99]:
            q, ok = rescale(b, factor)
            self.assertFalse(ok)
            np.testing.assert_array_equal(q, old)
        for factor in (0,-1,float("nan")):
            with self.assertRaises(ValueError):
                rescale(b, factor)
