import itertools
import unittest

import torch

from tools.amd_q2 import decode, pack, quantize
from tools.p1_pairs import refine_pairs


def _cost(w, x, q):
    x = x.double()
    error = w.double() - q.double()
    ridge = 0.1 * x.square().sum() / x.size(1)
    return (error @ x.T).square().sum(dim=-1) + ridge * error.square().sum(dim=-1)


def _oracle(w, x, q, s, topk):
    """Find the minimum row cost by evaluating every admissible candidate directly."""
    scales = s.repeat_interleave(64, dim=0).flatten()
    moves = [
        (col, q[col] + step * 2 * scale)
        for col, scale in enumerate(scales)
        for step in (-1, 1)
        if abs(q[col] + step * 2 * scale) <= 3 * scale
    ]
    singles = q.repeat(len(moves), 1)
    for i, (col, value) in enumerate(moves):
        singles[i, col] = value
    single_costs = _cost(w, x, singles).tolist()
    best_by_column = {}
    for (col, _), cost in zip(moves, single_costs):
        best_by_column[col] = min(best_by_column.get(col, float('inf')), cost)
    shortlist = set(sorted(best_by_column, key=best_by_column.get)[:topk])
    pairs = [
        (left, right)
        for left, right in itertools.combinations(moves, 2)
        if left[0] != right[0] and left[0] in shortlist and right[0] in shortlist
    ]
    doubles = q.repeat(len(pairs), 1)
    if pairs:
        left, right = zip(*pairs)
        row = torch.arange(len(pairs))
        for columns, values in (zip(*left), zip(*right)):
            doubles[row, list(columns)] = torch.stack(values)
    candidates = torch.cat((q[None], singles, doubles))
    return _cost(w, x, candidates).min()


class TestRefinePairs(unittest.TestCase):
    def test_pair_uses_a_direction_with_lower_individual_gain(self):
        x = torch.full((1, 64), 2.0)
        x[0, :2] = 1.0
        s = torch.ones(1, 1, 1)
        q = torch.ones(1, 64)
        w = q.clone()
        w[0, :2] += torch.tensor([1.5, -0.75])
        expected = q.clone()
        expected[0, :2] = torch.tensor([3.0, -1.0])

        self.assertTrue(torch.equal(refine_pairs(w, x, q, s, topk=1), q))
        self.assertTrue(torch.equal(refine_pairs(w, x, q, s, topk=2), expected))
        self.assertLess(_cost(w, x, expected).item(), _cost(w, x, q).item())

    def test_minimum_matches_exhaustive_search(self):
        generator = torch.Generator().manual_seed(778)
        w = torch.randn(4, 128, generator=generator)
        x = torch.randn(7, 128, generator=generator)
        x *= torch.rand(7, 1, generator=generator)
        _, (q, s) = quantize(w, x, steps=4)
        before = tuple(t.clone() for t in (w, x, q, s))
        for topk in (8, w.size(1)):
            with self.subTest(topk=topk):
                result = refine_pairs(w, x, q, s, topk=topk)
                self.assertEqual(result.dtype, torch.float32)
                self.assertEqual(result.shape, q.shape)
                delta = result - q
                width = 2 * s.squeeze(-1).repeat_interleave(64, dim=1)
                self.assertTrue(((delta == 0) | (delta.abs() == width)).all())
                self.assertTrue(((delta != 0).sum(dim=1) <= 2).all())
                decoded = decode(pack(result, s), *result.shape)
                torch.testing.assert_close(result, decoded, rtol=0, atol=0)
                self.assertTrue((_cost(w, x, decoded) <= _cost(w, x, q)).all())
                expected = torch.stack([_oracle(a, x, b, c, topk) for a, b, c in zip(w, q, s)])
                torch.testing.assert_close(_cost(w, x, decoded), expected, rtol=1e-12, atol=1e-12)
        for original, after in zip(before, (w, x, q, s)):
            self.assertTrue(torch.equal(original, after))

    def test_single_move_wins_at_saturation(self):
        x = torch.ones(1, 64)
        s = torch.ones(1, 1, 1)
        q = torch.full((1, 64), 3.0)
        w = q.clone()
        w[0, 0] = 1.0

        for topk in (0, 8):
            self.assertTrue(torch.equal(refine_pairs(w, x, q, s, topk=topk), w))

    def test_unobserved_or_already_optimal_inputs(self):
        s = torch.ones(2, 1, 1)
        q = torch.full((2, 64), -3.0)
        for x, w in (
            (torch.empty(0, 64), torch.zeros_like(q)),
            (torch.zeros(3, 64), torch.zeros_like(q)),
            (torch.ones(1, 64), q),
        ):
            result = refine_pairs(w, x, q, s)
            self.assertTrue(torch.equal(result, q))
            self.assertNotEqual(result.data_ptr(), q.data_ptr())
