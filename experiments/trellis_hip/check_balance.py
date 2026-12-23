"""CPU checks for offline balancing of gated expert weights."""
import unittest

import numpy as np

from balance import balance


def hidden(x, gu):
    gate, up = np.split(x @ gu.swapaxes(1, 2), 2, axis=-1)
    return gate / (1 + np.exp(-gate)) * up


class BalanceTests(unittest.TestCase):
    def test_silu_output_and_raw_moment(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 9, 5))
        gu = rng.normal(size=(2, 5, 6)).transpose(0, 2, 1)
        down = rng.normal(size=(2, 3, 5)).transpose(0, 2, 1)
        h = hidden(x, gu)
        raw = h.swapaxes(1, 2) @ h
        inputs = gu, down, raw
        originals = [v.copy() for v in inputs]
        w, d, gram = balance(*inputs)
        np.testing.assert_array_equal(w[:, :3], gu[:, :3].astype("f"))
        actual = hidden(x, w)
        np.testing.assert_allclose(actual @ d.swapaxes(1, 2), h @ down.swapaxes(1, 2),
                                   atol=3e-6, rtol=2e-6)
        np.testing.assert_allclose(gram, actual.swapaxes(1, 2) @ actual,
                                   atol=3e-6, rtol=2e-6)
        np.testing.assert_array_equal(gram, gram.swapaxes(1, 2))
        for src, original, out, repeat in zip(inputs, originals, (w, d, gram), balance(*inputs)):
            np.testing.assert_array_equal(src, original)
            np.testing.assert_array_equal(out, repeat)
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(out.flags.c_contiguous)
            self.assertFalse(np.shares_memory(src, out))

    def test_midpoint_clipping_and_dead_channels(self):
        up = np.array([[3, 4], [100, 0], [1, 0], [0, 0], [2, 3]], dtype="f")
        down = np.array([[0, -20], [1, 0], [0, 100], [3, 4], [0, 0]], dtype="f").T
        gu = np.concatenate((np.ones_like(up), up))
        scale = np.array([2, .25, 4, 1, 1])
        w, d, gram = balance(gu[None], down[None], np.ones((1, 5, 5)))
        np.testing.assert_array_equal(w[0, 5:], up * scale[:, None])
        np.testing.assert_array_equal(d[0], down / scale)
        np.testing.assert_array_equal(gram[0], np.outer(scale, scale))

    def test_extreme_finite_norms(self):
        # Squaring these channels in float32 would overflow or underflow.
        up = np.array([1e-30, 1e30], dtype="f")
        gu = np.r_[1, 1, up].reshape(1, 4, 1)
        down = (4 * up).reshape(1, 1, 2)
        w, d, _ = balance(gu, down, np.eye(2)[None])
        np.testing.assert_array_equal(w[0, 2:, 0], up * 2)
        np.testing.assert_array_equal(d[0, 0], up * 2)

    def test_invalid_inputs(self):
        arrays = (np.ones((1, 4, 3)), np.ones((1, 3, 2)), np.ones((1, 2, 2)))
        for a in arrays:
            for value in (np.nan, np.inf):
                a.flat[0] = value
                with self.assertRaises(ValueError):
                    balance(*arrays)
            a.flat[0] = 1
        gu, down, raw = arrays
        with self.assertRaises(ValueError):
            balance(gu, down, raw[:, :1])
        with self.assertRaises(ValueError):
            balance(gu, down * 4, raw * np.finfo("f").max)


if __name__ == "__main__":
    unittest.main()
