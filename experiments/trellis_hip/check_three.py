import unittest

import numpy as np


class FreshTests(unittest.TestCase):
    def test_overlap_within_window(self):
        from fresh_windows import grams
        a = np.arange(256, dtype="<i4")
        b = a + 1000
        self.assertTrue(grams(a).isdisjoint(grams(b)))
        b[-32:] = a[1:33]
        self.assertEqual(len(grams(a) & grams(b)), 1)


class StudyTests(unittest.TestCase):
    def test_exact_decoder(self):
        from qwen_three import decode
        from qwen_layer import decode_our
        rng = np.random.default_rng(12)
        for width in (512, 2048):
            blocks = rng.integers(0, 256, (16*width//64, 18), dtype="u1")
            blocks[:, :2].view("<u2")[:, 0] = rng.integers(1, 0x7c00, len(blocks))
            np.testing.assert_array_equal(decode(blocks, width), decode_our(blocks, (16, width)))
            blocks[2, :2] = 0
            with self.assertRaises(ValueError):
                decode(blocks, width)

    def test_empty_expert_and_counts(self):
        from qwen_three import moment
        np.testing.assert_array_equal(moment(np.empty((0, 2), "f")), np.eye(2))
        np.testing.assert_array_equal(moment(np.array([[2, 3]], "f")), [[4, 6], [6, 9]])

    def test_budget_and_pairing(self):
        from qwen_three import metrics
        x = np.ones((512, 2), "d")
        y = x.copy()
        y[:256] *= 2
        m = metrics(x, y)
        self.assertAlmostEqual(m["relative_l2"], .5**.5)
        self.assertEqual(m["windows"], [1., 0.])
        self.assertEqual(m["mean_window"], .5)


class TargetTests(unittest.TestCase):
    def test_ridge_around_source(self):
        from down_target import compensate
        # (2*d-3)^2 + (d-1)^2 has minimum at 7/5.
        w = np.ones((1, 1), dtype="f")
        tgt, gram = compensate(w, 3*w, 2*w, ridge=.25)
        np.testing.assert_allclose(tgt, [[1.4]], rtol=1e-6)
        np.testing.assert_array_equal(gram, [[4]])

    def test_normal_equations(self):
        from down_target import compensate
        rng = np.random.default_rng(42)
        w, z, q = (rng.normal(size=s).astype("f") for s in [(8, 5), (3, 5), (3, 5)])
        t, g = compensate(w, z, q)
        h = q.astype("d").T @ q
        np.testing.assert_allclose(g, h, atol=1e-6)
        grad = q.T @ (q @ t.T - z @ w.T) + .05*np.trace(h)/5 * (t-w).T
        np.testing.assert_allclose(grad, 0, atol=3e-6)
        np.testing.assert_array_equal(compensate(w, z, z)[0], w)
        with self.assertRaises(ValueError):
            compensate(w, z, q*0)


if __name__ == "__main__":
    unittest.main()
