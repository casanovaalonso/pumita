import unittest

import torch

from tools.amd_q2 import activation, objective
from tools.p1_router import effective_size, expert_samples, weight_inputs


class TestRouterCalibration(unittest.TestCase):
    def setUp(self):
        self.z = torch.arange(12, dtype=torch.float64).reshape(4, 3)
        self.ids = torch.arange(10, dtype=torch.int32).repeat(4, 1)
        self.ids[0, 7] = 15
        self.ids[2, 1] = 15
        self.ids[3, 5] = 15
        self.g = torch.arange(40, dtype=torch.float64).reshape(4, 10) / 40

    def test_selects_coefficients_by_row_and_column(self):
        x, weights = expert_samples(self.z, self.ids, self.g, 15)
        torch.testing.assert_close(x, self.z[[0, 2, 3]])
        torch.testing.assert_close(weights, self.g.new_tensor([7, 21, 35]) / 40)

    def test_narrow_ids_do_not_wrap_the_expert_id(self):
        x, weights = expert_samples(self.z, self.ids.to(torch.uint8), self.g, 256)
        self.assertEqual(len(x), 0)
        self.assertEqual(len(weights), 0)

    def test_empty_and_zero_weight_samples(self):
        for z, ids, g in (
            (self.z[:0], self.ids[:0], self.g[:0]),
            (self.z, self.ids, self.g),
        ):
            with self.subTest(rows=len(z)):
                x, weights = expert_samples(z, ids, g, 99)
                self.assertEqual(x.shape, (0, 3))
                self.assertEqual(weights.shape, (0,))
                torch.testing.assert_close(weight_inputs(x, weights), x)
                self.assertEqual(effective_size(weights), 0.0)
        self.assertEqual(effective_size(torch.zeros(3)), 0.0)

    def test_weighted_w2_cost_and_ridge(self):
        z, weights = expert_samples(self.z, self.ids, self.g, 15)
        w1 = torch.tensor([[1.0, -0.5, 0.0], [0.0, 0.0, 1.0]], dtype=z.dtype)
        x = activation(z @ w1.T)
        weighted_x = weight_inputs(x, weights)
        error = torch.tensor([[2.0, -1.0]], dtype=z.dtype)
        mass = weights.square()
        gram = x.T @ (x * mass[:, None])
        torch.testing.assert_close(weighted_x.T @ weighted_x, gram)
        ridge = 0.1 * gram.trace() / x.size(1)
        expected = ((error @ x.T).square() * mass).sum() + ridge * error.square().sum()
        self.assertAlmostEqual(objective(error, weighted_x), expected.item())
        self.assertNotEqual(objective(error, weighted_x), objective(error, x))

    def test_effective_size_uses_squared_coefficients(self):
        weights = torch.tensor([1.0, 2.0, 0.0], dtype=torch.float64)
        self.assertAlmostEqual(effective_size(weights), 25 / 17)
        self.assertAlmostEqual(effective_size(weights * 1e-250), 25 / 17)
        self.assertAlmostEqual(effective_size(weights * 1e250), 25 / 17)
        self.assertEqual(effective_size(torch.ones(4)), 4.0)

    def test_invalid_routing_data(self):
        duplicate_ids = self.ids.clone()
        duplicate_ids[0, 6] = 15
        invalid_g = self.g.clone()
        invalid_g[0, 7] = torch.nan
        for z, ids, g, expert in (
            (self.z[:, 0], self.ids, self.g, 15),
            (self.z, self.ids[:, :9], self.g, 15),
            (self.z, self.ids, self.g[:3], 15),
            (self.z, self.ids.float(), self.g, 15),
            (self.z, self.ids, self.g.long(), 15),
            (self.z, self.ids, self.g, -1),
            (self.z, self.ids, self.g, 15.0),
            (self.z, duplicate_ids, self.g, 15),
            (self.z, self.ids, invalid_g, 15),
            (self.z, self.ids, self.g.to("meta"), 15),
        ):
            with self.assertRaises(ValueError):
                expert_samples(z, ids, g, expert)

    def test_invalid_weight_vectors(self):
        for weights in (torch.ones(4, 1), torch.ones(4, dtype=torch.int64),
                        torch.full((4,), torch.inf)):
            with self.assertRaises(ValueError):
                effective_size(weights)
            with self.assertRaises(ValueError):
                weight_inputs(self.z, weights)
        with self.assertRaises(ValueError):
            weight_inputs(self.z, torch.ones(3))
        with self.assertRaises(ValueError):
            weight_inputs(self.z, torch.ones(4, device="meta"))


if __name__ == "__main__":
    unittest.main()
