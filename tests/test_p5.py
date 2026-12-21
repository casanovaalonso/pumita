import unittest

import torch

from tools.p5 import coactivation_stats, compensate


class JointResidualTest(unittest.TestCase):
    def setUp(self):
        self.ids = torch.tensor([[0, 1], [1, 0], [1, 2]])
        self.g = torch.tensor([[.5, 1.], [1., .5], [0., 1.]])
        self.errors = {
            0: torch.tensor([[2.], [2.]]),
            1: torch.tensor([[1.], [1.], [7.]]),
            2: torch.zeros(1, 1),
            3: torch.zeros(0, 1),
        }

    def test_selects_cancellation_and_caps_individual_damage(self):
        def propose(expert, residual, error, choice):
            if expert == 0:
                yield "flip", -error
                yield "larger", -1.5 * error
            if expert == 1:
                yield "degrade", 2 * error
            if expert == 2:
                yield "nonzero", torch.ones_like(error)

        choices, stats = compensate(self.ids, self.g, self.errors, propose)
        self.assertEqual(choices, {0: "flip", 1: None, 2: None, 3: None})
        self.assertEqual(stats["before"], {
            "mixture": 8., "diagonal": 4., "cross": 4., "individual_damage_p95": 0.})
        self.assertEqual(stats["after"], {
            "mixture": 0., "diagonal": 4., "cross": -4., "individual_damage_p95": 0.})
        self.assertEqual(stats["proposals"], 4)

    def test_reverse_traversal_and_full_sweep_rollback(self):
        offered = []
        evaluated = []

        def propose(expert, residual, error, choice):
            offered.append(expert)
            if expert == 0:
                torch.testing.assert_close(residual, torch.full((2, 1), 2.))
                self.assertIsNone(choice)
                yield "flip", -error

        def block_loss(residual):
            evaluated.append(residual.clone())
            return float((residual - 2.).square().sum())

        choices, stats = compensate(
            self.ids, self.g, self.errors, propose, reverse=True, sweeps=2,
            block_loss=block_loss)
        self.assertEqual(offered, [2, 1, 0, 2, 1, 0])
        self.assertEqual(choices, dict.fromkeys(self.errors))
        self.assertEqual(stats["rolled_back_sweeps"], 2)
        self.assertEqual(stats["accepted"], 0)
        self.assertEqual(stats["before"], stats["after"])
        torch.testing.assert_close(evaluated[1], torch.zeros(3, 1))

    def test_coactivations_count_unique_documents_and_use_real_coefficients(self):
        stats = coactivation_stats(self.ids, self.g, ["a", "a", "b"])
        self.assertEqual(stats, {(0, 1): {"count": 2, "weight_sum": 1., "documents": 1},
                                 (1, 2): {"count": 1, "weight_sum": 0., "documents": 1}})


if __name__ == "__main__":
    unittest.main()
