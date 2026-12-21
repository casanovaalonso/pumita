"""M05 local KL oracle on synthetic, exactly BF16-representable FFN weights."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import ablation64 as ref
from fisher64 import log_probs, predictive_fisher
sys.path.pop(0)


class LocalKLTests(unittest.TestCase):
    def test_jacobian_and_all_labels(self):
        for seed in ref.SEEDS:
            with self.subTest(seed=seed):
                self.check_derivatives(ref.fixture(seed))

    def check_derivatives(self, net):
        x = net.fit[:3]
        z, j, g, _ = ref.linearize(net, x)
        self.assertEqual(g.shape, (15, 192))
        np.testing.assert_allclose(g.T @ g, predictive_fisher(z, j), rtol=1e-10, atol=1e-12)
        h = 1e-5
        for index, direction in enumerate(np.eye(192)):
            plus = ref.forward(net, x, h * direction)
            minus = ref.forward(net, x, -h * direction)
            np.testing.assert_allclose((plus - minus)/(2*h), j[:, :, index], atol=1e-9, rtol=1e-6)
            grad = (log_probs(plus) - log_probs(minus))/(2*h)
            weighted = grad * np.sqrt(np.exp(log_probs(z))/len(x))
            np.testing.assert_allclose(weighted.ravel(), g[:, index], atol=1e-9, rtol=1e-6)

    def test_local_kl_curvature(self):
        net = ref.fixture(29)
        z, _, g, _ = ref.linearize(net, net.fit)
        self.assertAlmostEqual(ref.kl(z, z), 0., places=15)
        self.assertAlmostEqual(ref.kl(z, z + 1000), 0., places=12)
        self.assertAlmostEqual(ref.kl(np.zeros((1, 2)), np.log([[.75, .25]])),
                               .5*np.log(4/3), places=12)
        v = np.random.default_rng(42).normal(size=192)
        v /= np.linalg.norm(v)
        h = 1e-3
        observed = sum(ref.kl(z, ref.forward(net, net.fit, s*h*v)) for s in (-1, 1)) / h**2
        self.assertLess(abs(observed / np.sum((g @ v)**2) - 1), 1e-4)

    def test_ties_and_signs(self):
        self.assertIsNone(ref.spearman(np.ones(4), np.arange(4)))
        self.assertAlmostEqual(ref.spearman(np.array([2, 1, 1]), np.array([3, 5, 5])), -1.)
        s = ref.summary(np.array([1., 1., 0., 2.]), np.array([2., 2., 3., 1.]), 2)
        self.assertEqual(s["regret"], 2.)
        self.assertEqual(s["sign_matches"], 0)
        self.assertEqual(s["sign_trials"], 2)
        self.assertEqual(s["delta_kl"], 1.)
        self.assertEqual(s["delta_s"], -1.)

    def test_constant_rank_aggregate(self):
        fixed = ref.summary(np.ones(4), np.ones(4), 0)
        variable = ref.summary(np.arange(4.), np.arange(4.), 0)
        runs = [dict(arms=dict(D=dict(dev=s))) for s in (fixed, variable)]
        missing = ref.aggregate(runs[:1], "dev")["D"]
        self.assertIsNone(missing["spearman"])
        self.assertEqual(missing["spearman_defined"], 0)
        mixed = ref.aggregate(runs, "dev")["D"]
        self.assertEqual(mixed["spearman_defined"], 1)
        self.assertAlmostEqual(mixed["spearman"], 1.)

    def test_all_legal_combinations(self):
        run = ref.study(47)
        self.assertEqual(set(run["arms"]), {"A", "B", "C", "D", "E", "RND", "X", "PERM"})
        for arm, result in run["arms"].items():
            bank = run["banks"][result["bank"]]
            self.assertEqual(len(result["costs"]), 64)
            self.assertEqual(result["winner"], int(np.argmin(result["costs"])))
            for split in ("fit", "dev"):
                kl = np.array(bank[split])
                self.assertEqual(len(kl), 64)
                self.assertTrue(np.all(kl >= -1e-12))
                self.assertEqual(kl[0], run["original"][split])
                self.assertAlmostEqual(result[split]["regret"], kl[result["winner"]] - kl.min())
        d, e = (run["arms"][arm] for arm in ("D", "E"))
        self.assertEqual(d["bank"], e["bank"])
        self.assertEqual(d["bank_hash"], e["bank_hash"])
        self.assertEqual(e["evaluations"], 64)
        cross = np.array(e["costs"]) - d["costs"]
        self.assertGreater(np.ptp(cross), 1e-12)
        self.assertAlmostEqual(cross[e["winner"]], e["cross"], places=12)
        for split in ("fit", "dev"):
            observed = np.array(run["banks"][e["bank"]][split])
            residual = observed - observed[0] - (np.array(d["costs"]) - d["costs"][0])
            predicted = cross - cross[0]
            trials = np.abs(residual) > 1e-12
            actual = run["cross_vs_kl_residual"][split]
            self.assertEqual(actual["sign_trials"], int(trials.sum()))
            self.assertEqual(actual["sign_matches"], int(np.sum((residual * predicted > 0) & trials)))
