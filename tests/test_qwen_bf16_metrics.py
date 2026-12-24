"""Caldera score_top=0 reader and full-vocabulary quality checks."""
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
from qwen_bf16_metrics import compare


class Quality(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = self.root/"ref"
        self.test = self.root/"test"
        self.tokens = np.array([[0, 0, 1, 0], [1, 1, 0, 1]])
        for path, p in ((self.ref, [.8, .2]), (self.test, [.5, .5])):
            with path.open("xb") as f:
                for window in self.tokens:
                    for i in (1, 2):
                        f.write(struct.pack("<qi2f", i, window[i+1], *np.log(p)))

    def score(self):
        return compare(self.ref, self.test, self.tokens, first=1, vocab=2, block_rows=3)

    def test_explicit_direction_and_ppl(self):
        out = self.score()
        self.assertEqual(out["positions"], 4)
        self.assertAlmostEqual(out["ppl_reference"], 2.5)
        self.assertAlmostEqual(out["ppl_candidate"], 2.)
        self.assertAlmostEqual(out["kl_reference_to_candidate"], .8*math.log(1.6)+.2*math.log(.4))
        self.assertEqual(out["top1_agreement"], 1.)
        self.assertEqual(len(out["windows"]), 2)
        self.test.write_bytes(self.ref.read_bytes())
        self.assertEqual(self.score()["kl_reference_to_candidate"], 0.)

    def test_wrong_rows(self):
        data = self.test.read_bytes()
        for bad in (data[:-1], data + b"x", data[40:]+data[:40],
                    struct.pack("<q", 3)+data[8:], data[:12]+struct.pack("<f", math.nan)+data[16:],
                    data[:12]+bytes(8)+data[20:]):
            self.test.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.score()
