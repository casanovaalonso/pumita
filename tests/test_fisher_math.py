"""Independent tiny-network checks for predictive curvature (CPU only)."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd.curvature import delta_score, factor, score
# Avoid shadowing tools/reference.py used by the T1 tests.
sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
from fisher64 import HEAD, WEIGHTS, log_probs, predictive_fisher, tiny
sys.path.pop(0)

X = np.array([[1., 1.], [-.5, 1.2], [1.4, -.7], [.8, .2]])
STEPS = (1e-2, 1e-3, 1e-4)


def kl(x, step):
    teacher = log_probs(tiny(x, WEIGHTS)[0])
    student = log_probs(tiny(x, WEIGHTS + step)[0])
    return np.mean(np.sum(np.exp(teacher) * (teacher - student), axis=1))


def directions():
    rng = np.random.default_rng(42)
    for name, indices in zip(("gate", "up", "down", "joint"),
                             (slice(6), slice(6, 12), slice(12, 18), slice(None))):
        v = np.zeros(18)
        v[indices] = rng.normal(size=v[indices].size)
        yield name, v / np.linalg.norm(v)


class FisherMath(unittest.TestCase):
    def test_invalid_inputs(self):
        g = np.ones((4, 64))
        for r in (-1, 5, True, np.bool_(False), 1.0):
            with self.subTest(rank=r), self.assertRaises(ValueError):
                factor(g, r)
        b, d = factor(g, 0)
        self.assertEqual(b.shape, (0, 64))
        np.testing.assert_array_equal(d, np.full(64, 4.))
        e, f = np.ones(2), np.eye(2)
        for fn, args in [(factor, [g]), (score, [e, f]), (delta_score, [e, e, f]),
                         (predictive_fisher, list(tiny(X, WEIGHTS)))]:
            for i, a in enumerate(args):
                for bad in (np.nan, np.inf, -np.inf):
                    mutated = list(args)
                    mutated[i] = a.copy()
                    mutated[i].flat[0] = bad
                    if fn is factor:
                        mutated.append(1)
                    with self.subTest(fn=fn, arg=i, value=bad), self.assertRaises(ValueError):
                        fn(*mutated)

    def test_cancellation(self):
        f = np.ones((2, 2), dtype=np.float64)
        self.assertAlmostEqual(score(np.array([.1, .1]), f), .02, places=12)
        self.assertAlmostEqual(score(np.array([.1, -.1]), f), 0., places=12)

    def test_four_samples(self):
        g = np.random.default_rng(7).normal(size=(4, 64))
        f = g.T @ g
        self.assertLessEqual(np.linalg.matrix_rank(f), 4)
        b, d = factor(g, 4)
        np.testing.assert_allclose(b.T @ b + np.diag(d), f, atol=1e-10, rtol=1e-10)
        b, d = factor(g, 2)
        self.assertEqual(b.shape, (2, 64))
        self.assertTrue(np.all(d >= 0))
        values, vectors = np.linalg.eigh(f)
        expected = (vectors[:, -2:] * values[-2:]) @ vectors[:, -2:].T
        np.testing.assert_allclose(b.T @ b, expected, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(d, np.diag(f - expected), atol=1e-10, rtol=1e-10)

    def test_zero_signal(self):
        b, d = factor(np.zeros((4, 64)), 2)
        self.assertFalse(b.any() or d.any())
        f = b.T @ b + np.diag(d)
        e = np.ones(64)
        self.assertEqual(score(e, f), 0.)
        self.assertEqual(delta_score(e, -e, f), 0.)

    def test_logit_shift(self):
        z, j = tiny(X, WEIGHTS)
        shift = np.ones_like(j[:, :, :1])
        np.testing.assert_allclose(predictive_fisher(z, shift), 0., atol=1e-10)
        np.testing.assert_allclose(predictive_fisher(z + 1000., j + shift),
                                   predictive_fisher(z, j), atol=1e-10, rtol=1e-10)

    def test_large_common_shift(self):
        z = np.zeros((1, 5))
        for scale in (0., .125):
            with self.subTest(scale=scale):
                j = 1e6 + scale * np.arange(-2, 3).reshape(1, 5, 1)
                # Uniform variance of [-2, -1, 0, 1, 2] is exactly two.
                np.testing.assert_allclose(predictive_fisher(z, j), 2 * scale**2,
                                           atol=1e-10, rtol=0)

    def test_all_labels_and_derivatives(self):
        import torch
        from quant_amd.model import TYPE, mlp

        def logits(w):
            gate, up, down = w.split(6)
            matrices = dict(gate=gate.view(3, 2), up=up.view(3, 2), down=down.view(2, 3))
            return mlp(torch.from_numpy(X), matrices,
                       dict.fromkeys(matrices, TYPE.F32)) @ torch.from_numpy(HEAD).T

        w = torch.from_numpy(WEIGHTS)
        z, j = tiny(X, WEIGHTS)
        np.testing.assert_allclose(logits(w).numpy(), z, atol=1e-12, rtol=1e-12)
        jac = torch.autograd.functional.jacobian
        np.testing.assert_allclose(jac(logits, w).numpy(), j, atol=1e-12, rtol=1e-12)
        gradients = jac(lambda a: logits(a).log_softmax(-1), w).numpy()
        p = logits(w).softmax(-1).numpy()
        rows = (gradients * np.sqrt(p[..., None] / len(X))).reshape(-1, w.numel())
        np.testing.assert_allclose(rows.T @ rows, predictive_fisher(z, j),
                                   atol=1e-10, rtol=1e-8)

    def test_dense_delta(self):
        f = predictive_fisher(*tiny(X, WEIGHTS))
        e, delta = np.random.default_rng(12).normal(size=(2, 18))
        baseline = e @ f @ e / 2
        updated = (e + delta) @ f @ (e + delta) / 2
        self.assertAlmostEqual(score(e, f), baseline, places=12)
        self.assertAlmostEqual(delta_score(e, delta, f), updated - baseline, places=12)

    def test_variance_and_kl(self):
        z, j = tiny(X, WEIGHTS)
        f = predictive_fisher(z, j)
        np.testing.assert_allclose(f, f.T, atol=1e-10, rtol=0)
        self.assertGreaterEqual(np.linalg.eigvalsh(f)[0], -1e-10 * max(1, np.linalg.norm(f, 2)))
        p = np.exp(log_probs(z))
        for name, v in directions():
            with self.subTest(direction=name):
                dz = j @ v
                mean = np.sum(p * dz, axis=1, keepdims=True)
                variance = np.mean(np.sum(p * (dz - mean)**2, axis=1))
                curvature = 2 * score(v, f)
                self.assertGreater(variance, 1e-6)
                self.assertLessEqual(abs(curvature / variance - 1), 1e-8)
                errors = [abs((kl(X, h*v) + kl(X, -h*v)) / (h*h*curvature) - 1)
                          for h in STEPS]
                self.assertGreaterEqual(sum(err <= 1e-4 for err in errors), 2, errors)

    def test_reversal_on_new_input(self):
        # The second input coordinate flips the up derivative but leaves gate fixed.
        gate, up = np.eye(18)[[0, 7]] * .01
        for sign in (1, -1):
            x = np.array([[1., float(sign)]])
            f = predictive_fisher(*tiny(x, WEIGHTS))
            single = score(gate, f) + score(up, f)
            low, high = gate - sign * up, gate + sign * up
            self.assertLess(score(low, f), single)
            self.assertGreater(score(high, f), single)
            self.assertLess(kl(x, low), kl(x, high))
