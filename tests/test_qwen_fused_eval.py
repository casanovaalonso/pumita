"""The fused reader experiment must align expert choices by actual input position."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
from qwen_fused_eval import parse_routes, routing, generations, paired_summary


class RouteTests(unittest.TestCase):
    def setUp(self):
        self.tokens = np.arange(256, dtype="<i4")[None, :]
        self.ids = np.broadcast_to(np.arange(8), (40, 127, 8)).copy()
        self.ids[33, 2, 0] = 45

    def trace(self):
        blocks = []
        for i in range(0, 127, 8):
            part = self.ids[:, i:i+8, :]
            n = part.shape[1]
            blocks.extend(([128+i, n, 40, 8], self.tokens[0,128+i:128+i+n], part.ravel()))
        return np.concatenate(blocks).astype("<i4").tobytes()

    def test_alignment(self):
        parsed = parse_routes(self.trace(), self.tokens)
        np.testing.assert_array_equal(parsed[0], self.ids.transpose(1, 0, 2))

    def test_incomplete_or_wrong_input(self):
        buf = self.trace()
        for bad in (buf[:-4], buf + buf, buf + b"x"):
            with self.assertRaises(ValueError):
                parse_routes(bad, self.tokens)
        with self.assertRaises(ValueError):
            parse_routes(buf, self.tokens+1)
        for value in (1, -1, 256):
            self.ids[0, 65, 0] = value
            with self.assertRaises(ValueError):
                parse_routes(self.trace(), self.tokens)

    def test_set_and_order_are_distinct(self):
        a = parse_routes(self.trace(), self.tokens)
        b = a.copy()
        b[0,0,1,:2] = [1,0]
        b[0,1,1,0] = 90
        result = routing(a, b)
        self.assertEqual(result["changed_ordered"], 2)
        self.assertEqual(result["changed_sets"], 1)
        self.assertEqual(result["replaced"], 1)
        self.assertEqual(result["layers"][1]["changed_sets"], 1)

    def test_generation_divergence(self):
        result = generations([[1,2,3], [4,5]], [[1,6,3], [4]])
        self.assertEqual(result["same_streams"], 0)
        self.assertEqual(result["matching_tokens"], 3)
        self.assertEqual(result["positions"], 5)
        self.assertEqual(result["common_prefix"], [1,1])

    def test_zero_effect(self):
        result = paired_summary([{"nll_reference": 2., "nll_candidate": 2.}]*8)
        self.assertEqual(result["relative_ppl"], 0)
        self.assertEqual(result["ci95"], [0.,0.])
