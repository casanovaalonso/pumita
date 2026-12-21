import unittest

import torch

from tools.amd_q2 import decode, pack, quantize
from tools.p1_scales import refine_scales


def dense_sweep(w, x, q, s):
    """Reference sweep using a dense Hessian and direct costs per coordinate."""
    w, x, q, s = w.double(), x.double(), q.double(), s.double()
    ridge = 0.1 * x.square().mean(1).sum()
    hessian = x.T @ x + ridge * torch.eye(x.size(1), dtype=x.dtype)
    for row in range(w.size(0)):
        for group in range(s.size(1)):
            columns = slice(64 * group, 64 * (group + 1))
            levels = torch.zeros_like(w[row])
            old_scale = s[row, group]
            levels[columns] = ((q[row, columns] / old_scale + 3) / 2).round() * 2 - 3
            old_error = w[row] - q[row]
            without_group = old_error + old_scale * levels
            direction = hessian @ levels
            denominator = levels @ direction
            if denominator <= 0:
                continue
            optimum = (direction @ without_group) / denominator
            candidate = optimum.clamp_min(2**-24).half().double()
            if not candidate.isfinite():
                continue
            new_error = without_group - candidate * levels
            if new_error @ hessian @ new_error < old_error @ hessian @ old_error:
                q[row, columns] = candidate * levels[columns]
                s[row, group] = candidate
    return q.float(), s.float()


class TestScaleRefinement(unittest.TestCase):
    def test_dense_oracle_with_original_and_weighted_samples(self):
        rng = torch.Generator().manual_seed(81)
        w = torch.randn(4, 192, generator=rng)
        x = torch.randn(9, 192, generator=rng)
        weights = torch.linspace(0, 1, x.size(0))[:, None]
        for samples in (x, x * weights):
            with self.subTest(weighted=samples is not x):
                _, (q, s) = quantize(w, samples, 4)
                originals = [tensor.clone() for tensor in (w, samples, q, s)]
                q_new, s_new = refine_scales(w, samples, q, s)
                q_ref, s_ref = dense_sweep(w, samples, q, s)
                torch.testing.assert_close(q_new, q_ref, rtol=0, atol=0)
                torch.testing.assert_close(s_new, s_ref, rtol=0, atol=0)
                self.assertFalse(torch.equal(s, s_new))
                for tensor, original in zip((w, samples, q, s), originals):
                    torch.testing.assert_close(tensor, original, rtol=0, atol=0)

                code_bytes = q.numel() // 4
                encoded = pack(q_new, s_new)
                self.assertEqual(encoded[:code_bytes], pack(q, s)[:code_bytes])
                decoded = decode(encoded, *q.shape)
                torch.testing.assert_close(decoded, q_new, rtol=0, atol=0)
                calibration = samples.double()
                ridge = 0.1 * calibration.square().sum() / calibration.size(1)
                old_error = w.double() - q
                new_error = w.double() - decoded
                old_cost = ((old_error @ calibration.T).square().sum(1)
                            + ridge * old_error.square().sum(1))
                new_cost = ((new_error @ calibration.T).square().sum(1)
                            + ridge * new_error.square().sum(1))
                self.assertTrue((new_cost < old_cost).all())

    def test_single_sample_couples_groups_in_sweep_order(self):
        q = torch.ones(1, 128)
        s = torch.ones(1, 2, 1)
        w = q.clone()
        w[:, 64:] = 5
        x = torch.zeros(1, 128)
        x[:, [0, 64]] = 1
        q_new, s_new = refine_scales(w, x, q, s)

        first = torch.tensor(1 + 4 / 1.1).half().float()
        second = torch.tensor(1 + (5 - first.item() + 0.4) / 1.1).half().float()
        expected = torch.stack((first, second)).view_as(s)
        torch.testing.assert_close(s_new, expected, rtol=0, atol=0)
        torch.testing.assert_close(q_new, expected.expand(-1, -1, 64).reshape_as(q), rtol=0, atol=0)

    def test_empty_and_zero_calibration_preserve_quantization(self):
        w = torch.full((2, 64), 7.0)
        q = torch.ones_like(w)
        s = torch.ones(2, 1, 1)
        for samples in (torch.empty(0, 64), torch.zeros(4, 64)):
            with self.subTest(samples=samples.size(0)):
                q_new, s_new = refine_scales(w, samples, q, s)
                torch.testing.assert_close(q_new, q, rtol=0, atol=0)
                torch.testing.assert_close(s_new, s, rtol=0, atol=0)
                self.assertNotEqual(q_new.data_ptr(), q.data_ptr())
                self.assertNotEqual(s_new.data_ptr(), s.data_ptr())

    def test_fp16_positive_floor_and_overflow(self):
        values = torch.tensor([0.0, -2.0, 65510.0, 70000.0])
        w = values[:, None].expand(-1, 64)
        q = torch.ones_like(w)
        s = torch.ones(4, 1, 1)
        x = torch.ones(1, 64)

        q_new, s_new = refine_scales(w, x, q, s)
        expected = torch.tensor([2**-24, 2**-24, 65504.0, 1.0]).view_as(s)
        torch.testing.assert_close(s_new, expected, rtol=0, atol=0)
        torch.testing.assert_close(q_new, expected.view(-1, 1).expand_as(q), rtol=0, atol=0)

    def test_equal_cost_keeps_previous_scale(self):
        s = torch.full((1, 1, 1), 1 + 2**-10)
        q = s.flatten().expand(1, 64).clone()
        w = torch.full_like(q, 1 + 2**-11)
        x = torch.zeros(1, 64)
        x[:, 0] = 1

        q_new, s_new = refine_scales(w, x, q, s)
        torch.testing.assert_close(q_new, q, rtol=0, atol=0)
        torch.testing.assert_close(s_new, s, rtol=0, atol=0)
