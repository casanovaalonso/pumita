import unittest

import torch

from tools import p3
from tools.amd_q2 import rotate as rotate_fixed


class TestSeededRotation(unittest.TestCase):
    def test_roundtrip_and_fixed_control(self):
        x = torch.randn(4, 192, dtype=torch.float64)
        self.assertTrue(torch.equal(p3.rotate(x), rotate_fixed(x)))
        for seed in (0, 1, 15, 2**32 - 1):
            rotated = p3.rotate(x, seed)
            if seed:
                self.assertFalse(torch.equal(rotated, rotate_fixed(x)))
            torch.testing.assert_close(p3.inverse(rotated, seed), x)
            torch.testing.assert_close(rotated @ rotated.T, x @ x.T)

    def test_seed_matches_uint32_shader_arithmetic(self):
        seed = 0xFFFFFFFF
        mask = 0xFFFFFFFF
        expected = []
        for j in range(1, 193):
            z = (j + seed * 0x9E3779B9) & mask
            z = ((z ^ (z >> 16)) * 0x7FEB352D) & mask
            z = ((z ^ (z >> 15)) * 0x846CA68B) & mask
            expected.append(1 - 2 * ((z ^ (z >> 16)) >> 31))
        x = torch.randn(2, 192)
        self.assertTrue(torch.equal(p3.rotate(x, seed), rotate_fixed(x * torch.tensor(expected))))

    def test_choose_scores_in_candidate_order(self):
        calls = []

        def score(seed):
            calls.append(seed)
            return seed != 5 and seed != 3

        self.assertEqual(p3.choose(iter([7, 5, 3, 0]), score), 5)
        self.assertEqual(calls, [7, 5, 3, 0])
        with self.assertRaises(ValueError):
            p3.choose([], score)
        with self.assertRaises(ValueError):
            p3.choose([0], lambda _: float("nan"))


class TestLatentBases(unittest.TestCase):
    def test_input_and_output_equivalence(self):
        def random(*shape):
            return torch.randn(*shape, dtype=torch.float64)

        x, down, w1 = random(7), random(4, 7), random(3, 5, 4)
        a = p3.givens(4, [(0, 3, 0.4), (0, 1, -0.3)])
        new_down, new_w1 = p3.input_basis(down, w1, a)
        torch.testing.assert_close(new_w1 @ (new_down @ x), w1 @ (down @ x))

        up, gain, w2 = random(7, 4), random(4), random(3, 4, 5)
        weights = torch.softmax(random(3), dim=0)
        hidden = torch.tanh(w1 @ (down @ x))
        b = p3.givens(4, [(0, 2, 0.75), (2, 3, -0.2)])

        def output(up, gain, w2):
            routed = (w2 @ hidden.unsqueeze(-1)).squeeze(-1)
            y = weights @ routed
            return up @ (gain * y * (y.square().mean() + 1e-5).rsqrt())

        torch.testing.assert_close(output(*p3.output_basis(up, gain, w2, b)), output(up, gain, w2))


if __name__ == "__main__":
    unittest.main()
