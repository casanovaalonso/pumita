import unittest

import numpy as np


class JointTests(unittest.TestCase):
    def test_derivatives_include_silu_and_router(self):
        from local_gain import jacobian_terms
        rng = np.random.default_rng(16)
        gate, up = rng.normal(size=(2, 6, 3))
        d = rng.normal(size=(4, 3))
        p = rng.random(size=6)
        target = rng.normal(size=(6, 4))
        def simulate(v):
            g = gate * v[:3]
            h = g/(1+np.exp(-g))*up*v[3:6]
            return (h @ d.T) * v[6:]
        v = np.ones(10)
        num, den = jacobian_terms(gate, up, d, p, target)
        for k, unit in enumerate(np.eye(10)):
            j = (simulate(v+1e-5*unit)-simulate(v-1e-5*unit))/(2e-5)
            self.assertAlmostEqual(num[k], np.sum(j*(target-simulate(v))*p[:,None]**2), places=7)
            self.assertAlmostEqual(den[k], np.sum((j*p[:,None])**2), places=7)

    def test_cross_expert_step(self):
        from local_gain import mixture_step
        # Both selected experts underestimate a 10 by giving 4+4.
        y = np.array([[4., 0.]])
        delta = mixture_step(y, np.array([[2., 1.]]), 2)
        self.assertTrue(0 < delta[0] <= .2)
        self.assertEqual(delta[1], 0.)
        self.assertLess(abs(10-8*(1+delta[0])), 2)

    def test_packed_fit_and_exact_mixture(self):
        from types import SimpleNamespace
        import gguf
        from qwen_three import decode
        from qwen_layer import hidden
        from local_gain import fit_expert, fit_mixture
        rng = np.random.default_rng(42)
        n = 512
        packed = rng.integers(0, 256, (1, 3, n*n//64, 18), dtype="u1")
        packed[:, :, :, :2].view("<f2")[:] = .04
        packed = packed.reshape(1, 3, -1)
        g, u, d = (decode(b, n) for b in packed[0])
        x = rng.normal(size=(8, n)).astype("f")
        train = (x, np.zeros((len(x),1), int), np.ones((len(x),1), "f"))
        def banks(down):
            return [SimpleNamespace(data=t[None], tensor_type=gguf.GGMLQuantizationType.F32)
                    for t in (g, u, down)]
        y = hidden(x, g, u) @ d.T
        original, accepted = fit_expert(packed[0], x, train[2][:,0], y, decode)
        self.assertFalse(accepted)
        np.testing.assert_array_equal(original, packed[0])
        unchanged, ratio = fit_mixture(packed, train, banks(d), decode)
        np.testing.assert_array_equal(unchanged, packed)
        self.assertEqual(ratio, 1.)
        adjusted, ratio = fit_mixture(packed, train, banks(d*1.1), decode)
        self.assertLess(ratio, 1.)
        np.testing.assert_array_equal(adjusted[:,:2], packed[:,:2])
        np.testing.assert_array_equal(adjusted.reshape(-1,18)[:,2:], packed.reshape(-1,18)[:,2:])

    def test_all_zero(self):
        from local_gain import proposal
        np.testing.assert_array_equal(proposal(np.zeros(4), np.zeros(4)), np.ones(4))


if __name__ == "__main__":
    unittest.main()
