import unittest

import numpy as np
from qwen_refit import row_gains


class RefitTests(unittest.TestCase):
    def test_exact_gain_and_zero(self):
        x = np.eye(3, dtype="f")
        q = x.copy()
        q[2] = 0
        w = np.diag([.9, 1.15, 2.]).astype("f")
        np.testing.assert_allclose(row_gains(x, w, q), [.9, 1.15, 1.], rtol=1e-6)

    def test_curvature(self):
        x = np.array([[10, 0], [0, 1]], dtype="f")
        q = np.ones((1, 2), "f")
        w = np.array([[1.1, .9]], dtype="f")
        gram = x.T @ x
        gram += np.eye(2) * (.05 * np.trace(gram) / 2)
        expected = (w @ gram @ q.T) / (q @ gram @ q.T)
        np.testing.assert_allclose(row_gains(x, w, q), expected.ravel(), rtol=1e-6)

if __name__ == "__main__":
    unittest.main()
