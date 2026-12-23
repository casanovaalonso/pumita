import unittest

import numpy as np

from qwen_layer import errors, routing, accumulate, check_repeat, window_errors, moments


class LayerTests(unittest.TestCase):
    def test_routes_and_mixture(self):
        x = np.eye(2, dtype="f")
        logits = np.array([[0, 0, -1], [1, 0, 1]], dtype="f")
        ids, p = routing(x, logits.T, 2)
        np.testing.assert_array_equal(ids, [[0, 1], [0, 2]])
        out = np.zeros_like(x)
        for expert in range(3):
            i, j = np.nonzero(ids == expert)
            accumulate(out, i, p[i, j], x[i] * (expert + 1))
        np.testing.assert_array_equal(out, [[1.5, 0], [0, 2]])
        self.assertAlmostEqual(errors(out, out * 2)["relative_l2"], 1.)
        self.assertAlmostEqual(errors(out, out * 2)["cosine"], 1.)

    def test_check_repeat(self):
        x = np.zeros(20, dtype="u1")
        y = x.copy()
        y[-1] = 1
        with self.assertRaises(ValueError):
            check_repeat(x, y)

    def test_isolated_windows(self):
        x = np.ones((512, 2), "f")
        y = x.copy()
        y[256:] *= 2
        self.assertEqual(window_errors(x, y), [0., 1.])

    def test_dev_does_not_change_fit(self):
        x = np.ones((16386, 2), "f")
        ids = np.zeros((len(x), 1), dtype=int)
        w = [np.eye(2, dtype="f")] * 2
        before = moments(x, ids, 0, w)
        x[16384:] = 9999
        np.testing.assert_array_equal(moments(x, ids, 0, w), before)


if __name__ == "__main__":
    unittest.main()
