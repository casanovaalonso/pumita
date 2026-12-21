"""Independent CPU checks for finite-bank selection and diagonal search."""

from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd.curvature import score
from quant_amd.rerank import select


class FisherRerank(unittest.TestCase):
    def test_original_retained(self):
        rng = np.random.default_rng(128)
        errors = rng.normal(size=(3, 4, 64))
        errors.flags.writeable = False
        bank = SimpleNamespace(errors=errors)
        g = rng.normal(size=(15, 192))
        f = g.T @ g
        expected = min((score(errors[range(3), ix].ravel(), f), ix)
                       for ix in product(range(4), repeat=3))
        ix, cost, cross = select(bank, f)
        self.assertEqual(ix, expected[1])
        self.assertAlmostEqual(cost, expected[0], places=10)
        selected = errors[range(3), ix].ravel()
        original = errors[:, 0].ravel()
        self.assertLessEqual(score(selected, f), score(original, f) + 1e-10)
        blocks = [slice(i, i + 64) for i in range(0, 192, 64)]
        individual = sum(score(selected[s], f[s, s]) for s in blocks)
        self.assertAlmostEqual(cross, cost - individual, places=10)

    def test_tie_prefers_original(self):
        errors = np.ones((3, 4, 64))
        bank = SimpleNamespace(errors=errors)
        self.assertEqual(select(bank, np.zeros((192, 192))), ((0, 0, 0), 0., 0.))
        self.assertEqual(select(bank, np.eye(192)), ((0, 0, 0), 96., 0.))
        errors[0, 1:3] = 0.
        errors[2, 2:] = 0.
        self.assertEqual(select(bank, np.eye(192)), ((1, 0, 2), 32., 0.))

    def test_cross_projection_changes_choice(self):
        errors = np.zeros((3, 4, 64))
        errors[:, :, 0] = [[1, -2, 4, 5], [1, 6, 7, 8], [1, 9, 10, 11]]
        bank = SimpleNamespace(errors=errors)
        f = np.ones((192, 192))
        self.assertEqual(select(bank, np.eye(192)), ((0, 0, 0), 1.5, 0.))
        self.assertEqual(select(bank, f), ((1, 0, 0), 0., -3.))

    def test_each_of_64_triples_can_win(self):
        metric = np.eye(192)
        for ix in product(range(4), repeat=3):
            errors = np.ones((3, 4, 64))
            errors[range(3), ix] = 0.
            with self.subTest(ix=ix):
                self.assertEqual(select(SimpleNamespace(errors=errors), metric), (ix, 0., 0.))

    def test_symmetry_is_independent_of_metric_scale(self):
        errors = np.zeros((3, 4, 64))
        errors[:2, :, 0] = 1.
        bank = SimpleNamespace(errors=errors)
        for scale in (1e-16, 1., 1e16):
            with self.subTest(scale=scale):
                f = np.eye(192) * scale
                f[0, 64] = scale
                with self.assertRaises(ValueError):
                    select(bank, f)
                f[64, 0] = scale
                self.assertEqual(select(bank, f), ((0, 0, 0), 2 * scale, scale))

    def test_invalid_metric_or_bank(self):
        f = np.eye(192)
        errors = np.zeros((3, 4, 64))
        for bad in [f[:64, :64], np.triu(np.ones_like(f)), f * np.nan]:
            with self.assertRaises(ValueError):
                select(SimpleNamespace(errors=errors), bad)
        for bad in [errors[:, :3], errors[:, :1], errors * np.nan]:
            with self.assertRaises(ValueError):
                select(SimpleNamespace(errors=bad), f)

    def test_exhaustive_diagonal_vs_correlated(self):
        from quant_amd.candidates import viterbi_symbols

        # Dyadic data keep all diagonal sums exactly representable in FP32.
        rng = np.random.default_rng(413)
        table = rng.integers(-32, 33, 4096) / 16
        target = rng.integers(-13, 14, 8) / 8
        g = rng.integers(-2, 3, (4, 8))
        f = g.T @ g + np.eye(8)
        scale = .5
        # Each path is one base-4 integer, oldest digit first. Its prefix
        # modulo 4**6 is the state, independent of the Viterbi recursion.
        paths = np.arange(4**8)
        states = (paths[:, None] >> np.arange(14, -1, -2)) & 4095
        e = scale * table[states] - target
        diagonal = e**2 @ f.diagonal() / 2
        correlated = ((e @ f) * e).sum(axis=1) / 2
        symbols = viterbi_symbols(target, f.diagonal(), scale, table)
        self.assertEqual(symbols.shape, (8,))
        self.assertTrue(np.all((0 <= symbols) & (symbols < 4)))
        path = int(symbols @ (4 ** np.arange(7, -1, -1)))
        self.assertEqual(diagonal.shape, (65536,))
        self.assertEqual(path, int(diagonal.argmin()))
        self.assertEqual(diagonal[path], 13.62255859375)
        self.assertEqual(correlated[path] - correlated.min(), 12.48583984375)
        shortlist = np.argsort(diagonal, kind="stable")[:4]
        self.assertGreater(correlated[shortlist].min(), correlated.min())


if __name__ == "__main__":
    unittest.main()
