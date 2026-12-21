import unittest

import torch

from tools.amd_q2 import activation, rotate
from tools.p4 import apply, choose, heuristic_orders, inverse, physical_groups


class TestP4(unittest.TestCase):
    def setUp(self):
        rng = torch.Generator().manual_seed(7)
        self.w1 = torch.randn(192, 8, generator=rng)
        self.w2 = torch.randn(9, 192, generator=rng)
        self.x = torch.randn(5, 8, generator=rng)

    def test_float_output_and_inverse(self):
        order = torch.randperm(192, generator=torch.Generator().manual_seed(13))
        w1, w2 = apply(self.w1, self.w2, order)
        hidden = activation(self.x @ self.w1.T)
        torch.testing.assert_close(activation(self.x @ w1.T), hidden[:, order])
        torch.testing.assert_close(
            hidden[:, order] @ w2.T, hidden @ self.w2.T, atol=1e-4, rtol=1e-5
        )
        restored = apply(w1, w2, inverse(order))
        self.assertTrue(torch.equal(restored[0], self.w1))
        self.assertTrue(torch.equal(restored[1], self.w2))
        with self.assertRaises(ValueError):
            inverse(torch.tensor([0, 0]))

    def test_physical_groups_and_heuristics(self):
        groups = physical_groups(192)
        basis = rotate(torch.eye(192)).ne(0).reshape(192, 3, 64).any(dim=-1)
        for group, positions in enumerate(groups):
            self.assertTrue(torch.equal(basis[:, group].nonzero().flatten(), positions))
        energy, norms, spread = list(heuristic_orders(self.w1, self.w2, self.x))
        for order in (energy, norms, spread):
            inverse(order)
        ranked = self.w2.square().sum(0).argsort(descending=True, stable=True)
        self.assertTrue(torch.equal(norms[groups].flatten(), ranked))
        self.assertTrue(torch.equal(spread[groups].T.flatten(), ranked))

    def test_seed_budget_and_between_group_swaps(self):
        def run():
            seen = []

            def score(order):
                seen.append(order.clone())
                return 0.0

            best = choose(self.w1, self.w2, self.x, score, random_count=10, swaps=9, seed=3)
            return best, torch.stack(seen)

        best, attempts = run()
        torch.testing.assert_close(attempts, run()[1])
        self.assertEqual(len(attempts), 23)
        identity = torch.arange(192)
        self.assertTrue(torch.equal(best, identity))
        for order in attempts[-9:]:
            first, second = (order != identity).nonzero().flatten().tolist()
            self.assertNotEqual(first % 3, second % 3)

    def test_selects_lowest_scored_candidate(self):
        target = list(heuristic_orders(self.w1, self.w2, self.x))[-1]
        best = choose(self.w1, self.w2, self.x, lambda order: (order != target).sum())
        self.assertTrue(torch.equal(best, target))


if __name__ == "__main__":
    unittest.main()
