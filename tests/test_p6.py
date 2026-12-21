import unittest
from unittest.mock import patch

import torch

from tools import p6
from tools.amd_q2 import activation, decode, pack, rotate
from tools.p6 import diagnostics, refine


def fixture():
    x = rotate(torch.eye(64)).T[:1].contiguous()
    xr = rotate(x)
    w1 = 3 * x.repeat(2, 1)
    w2 = torch.tensor([[1.0, -1.0]])
    q = torch.ones_like(w1)
    scales = torch.ones((2, 1, 1))
    return w1, w2, x, xr, q, scales


class P6Tests(unittest.TestCase):
    def test_chunked_scoring_matches_dense_and_bounds_candidate_batches(self):
        rng = torch.Generator().manual_seed(7)
        xr = torch.randn(19, 8, generator=rng)
        q = torch.randn(9, 8, generator=rng)
        pre = xr @ q.T
        hidden = activation(pre)
        linear = torch.randn(pre.shape, generator=rng)
        curvature = torch.rand(len(q), generator=rng)
        rows = torch.randint(len(q), (49,), generator=rng)
        cols = torch.randint(q.size(1), (49,), generator=rng)
        values = q[rows, cols] + 2
        delta = activation(pre.T[rows] + 2 * xr.T[cols]) - hidden.T[rows]
        dense_cost = 2 * (delta * linear.T[rows]).sum(1) + delta.square().sum(1) * curvature[rows]

        with patch.object(p6, "_SCORING_ELEMENTS", 5 * len(xr)):
            with patch.object(p6, "_candidate_delta", wraps=p6._candidate_delta) as calculate:
                cost = p6._score_candidates(rows, cols, values, xr, q, pre, hidden, linear, curvature)
        torch.testing.assert_close(cost, dense_cost)
        self.assertEqual([len(call.args[0]) for call in calculate.call_args_list], [5] * 9 + [4])

    def test_chunk_boundaries_preserve_pair_selection_and_shortlist_recomputation(self):
        w1, w2, x, xr, q, scales = fixture()
        expected, expected_stats = refine(w1, w2, x, xr, q, scales, w2, budget=1)
        with patch.object(p6, "_SCORING_ELEMENTS", 1):
            with patch.object(p6, "_candidate_delta", wraps=p6._candidate_delta) as calculate:
                result, stats = refine(w1, w2, x, xr, q, scales, w2, budget=1)

        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        self.assertEqual(stats, expected_stats)
        batches = [len(call.args[0]) for call in calculate.call_args_list]
        self.assertEqual(batches, [1] * stats["single_evaluations"] + [stats["single_evaluations"]])
        self.assertEqual(stats["pair_changes"], 1)

    def test_search_budget_and_empty_proposals(self):
        w1, w2, x, xr, q, scales = fixture()
        result, stats = refine(w1, w2, x, xr, q, scales, w2, budget=0)
        torch.testing.assert_close(result, q, rtol=0, atol=0)
        self.assertEqual(stats["evaluations"], 0)
        self.assertEqual(stats["objective_before"], stats["objective_after"])
        for invalid in (-1, 0.5, True):
            with self.subTest(budget=invalid), self.assertRaises(ValueError):
                refine(w1, w2, x, xr, q, scales, w2, budget=invalid)

        result, stats = refine(w1[:0], w2[:, :0], x, xr, q[:0], scales[:0], w2[:, :0])
        self.assertEqual(result.shape, q[:0].shape)
        self.assertEqual(stats["evaluations"], 0)

    def test_only_top_32_deltas_are_recomputed_for_pairs(self):
        rng = torch.Generator().manual_seed(11)
        x = torch.randn(17, 64, generator=rng)
        w1 = torch.randn(40, 64, generator=rng)
        w2 = torch.randn(4, 40, generator=rng)
        q = torch.ones_like(w1)
        scales = torch.ones((len(w1), 1, 1))

        with patch.object(p6, "_SCORING_ELEMENTS", 7 * len(x)):
            with patch.object(p6, "_candidate_delta", wraps=p6._candidate_delta) as calculate:
                _, stats = refine(w1, w2, x, rotate(x), q, scales, w2, budget=1)

        batches = [len(call.args[0]) for call in calculate.call_args_list]
        self.assertGreater(stats["single_evaluations"], 32)
        self.assertEqual(sum(batches[:-1]), stats["single_evaluations"])
        self.assertLessEqual(max(batches[:-1]), 7)
        self.assertEqual(batches[-1], 32)
        self.assertLessEqual(stats["objective_after"], stats["objective_before"])

    def test_pair_can_improve_when_both_single_moves_increase_cost(self):
        w1, w2, x, xr, q, scales = fixture()
        refined, stats = refine(w1, w2, x, xr, q, scales, w2, budget=1)

        assert stats["pair_changes"] == 1
        assert stats["single_changes"] == 0
        assert stats["objective_after"] == 0 < stats["objective_before"]
        torch.testing.assert_close(refined[:, 0], torch.tensor([3.0, 3.0]))
        torch.testing.assert_close(refined, decode(pack(refined, scales), *q.shape), rtol=0, atol=0)
        torch.testing.assert_close(q, torch.ones_like(q))


    def test_quantized_w2_objective_uses_original_block_target(self):
        w1, w2, x, xr, q, scales = fixture()
        effective = torch.tensor([[1.0, 0.0]])
        refined, stats = refine(w1, w2, x, xr, q, scales, effective, budget=1)
        original_hidden = activation(x @ w1.T)
        new_hidden = activation(xr @ refined.T)
        exact = (new_hidden @ effective.T - original_hidden @ w2.T).square().sum()
        assert stats["after"]["block_energy"] == exact.item() == 0
        assert stats["after"]["interaction"] < 0
        assert stats["objective_after"] < stats["objective_before"]


    def test_svd_distinguishes_visible_and_null_components(self):
        w2 = torch.tensor([[1.0, 1.0]])
        hidden = torch.tensor([[2.0, 2.0], [2.0, 2.0]])
        estimate = torch.tensor([[3.0, 1.0], [3.0, 3.0]])
        stats = diagnostics(w2, w2, hidden, estimate, svd=True)
        assert stats["rank"] == stats["nullity"] == 1
        assert stats["rank_threshold"] > 0
        assert stats["hidden_energy"] == stats["visible_energy"] == 4
        torch.testing.assert_close(stats["projected_visible_energy"], 2.0)
        torch.testing.assert_close(stats["projected_invisible_energy"], 2.0)
        assert stats["projected_invisible_output_energy"] < 1e-10


    def test_empty_calibration_preserves_grid(self):
        w1, w2, x, xr, q, scales = fixture()
        result, stats = refine(w1, w2, x[:0], xr[:0], q, scales, w2)
        torch.testing.assert_close(result, q)
        assert stats["evaluations"] == 0
        assert stats["objective_after"] == 0
