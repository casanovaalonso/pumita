import math
import unittest

from evaluation.moe_intervals import intervals


class TestIntervals(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(doc_id=f"{domain}-{i}", domain=domain, count=127,
                 teacher_nll_sum=127*math.log(p), candidate_nll_sum=127*math.log(2*p),
                 kl_sum=127*i)
            for domain in ("code", "prose_es", "math_en", "prose_en")
            for i, p in enumerate((2, 8))
        ]

    def test_paired_log_space(self):
        result = intervals(self.rows, 2)
        self.assertAlmostEqual(result["overall"]["teacher_ppl"]["point"], 4)
        self.assertAlmostEqual(result["overall"]["kl"]["point"], .5)
        for group in result.values():
            for value in group["ppl_ratio"].values():
                self.assertAlmostEqual(value, 2)
        self.assertEqual(result, intervals(self.rows[::-1], 2))

    def test_invalid_run(self):
        for rows in [self.rows[:-1], self.rows[:-1]+self.rows[-2:-1],
                     self.rows[:-1]+[dict(self.rows[-1], count=1)],
                     self.rows[:-1]+[dict(self.rows[-1], kl_sum=float("nan"))]]:
            with self.assertRaises(ValueError):
                intervals(rows, 2)
