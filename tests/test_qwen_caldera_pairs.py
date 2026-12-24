"""Aggregation must weight positions and keep each KL direction explicit."""
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
from qwen_caldera_pairs import aggregate


class PairTests(unittest.TestCase):
    def test_ppl_from_mean_nll_not_mean_ppl(self):
        def item(n, ref, cand, kl):
            return dict(positions=n, nll_reference=ref, nll_candidate=cand,
                        kl_reference_to_candidate=kl, top1_agreement=.5)
        pair = aggregate([item(2, 0, math.log(4), .3), item(1, math.log(8), math.log(4), 0)])
        self.assertAlmostEqual(pair["ppl_reference"], 2)
        self.assertAlmostEqual(pair["ppl_candidate"], 4)
        self.assertAlmostEqual(pair["kl_reference_to_candidate"], .2)
        self.assertEqual(pair["positions"], 3)
        with self.assertRaises(ValueError):
            aggregate([])
        with self.assertRaises(ValueError):
            aggregate([item(3, 0, float("nan"), .1)])
