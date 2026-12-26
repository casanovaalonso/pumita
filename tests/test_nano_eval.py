"""Numerical controls for the optional text-only evaluator."""

import math
import unittest
from importlib.util import find_spec
from pathlib import Path

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch teacher")

import torch

from pumita.quantizers import decode_matrix
from pumita.quantizers._reference import load_levels
from scripts.nano_text.archive import inverse_blocks
from scripts.nano_text.evaluate import route_delta
from scripts.nano_text.metrics import score_pair, token_scores

TABLE = Path(__file__).resolve().parents[1] / "formats/trellis-h64-v1/levels.f32le"


class EvalTests(unittest.TestCase):
    def test_decode_matches_independent_reference(self):
        levels = torch.from_numpy(load_levels(TABLE).copy())
        for cols in (768, 4096):
            raw = np.random.default_rng(cols).integers(0, 256, (3, 4, cols // 64, 18), dtype=np.uint8)
            raw[:, :, :, :2] = np.array([179, 32], dtype=np.uint8)
            actual = inverse_blocks(torch.from_numpy(raw), levels, cols)
            for x, y in zip(raw, actual, strict=True):
                expected = decode_matrix(x.tobytes(), 4, cols, "h64", TABLE)
                self.assertTrue(torch.equal(y, torch.from_numpy(expected).bfloat16()))
            raw[0, 0, 0, :2] = 0
            with self.assertRaises(ValueError):
                inverse_blocks(torch.from_numpy(raw), levels, cols)

    def test_kl_direction_and_identity(self):
        a = torch.tensor([[math.log(3), 0.0]])
        b = torch.ones_like(a)
        y = torch.tensor([0])
        score = token_scores(a, b, y)
        self.assertAlmostEqual(float(score["source_nll"]), -math.log(0.75), places=6)
        self.assertAlmostEqual(float(score["kl"]), 0.75 * math.log(1.5) + 0.25 * math.log(0.5), places=6)
        self.assertEqual(float(token_scores(a, a, y)["kl"]), 0.0)

    def test_sequence_boundaries_and_answer_scoring(self):
        docs = [
            dict(id=1, domain="example", split="fresh", ids=[0, 2, 1]),
            dict(id=2, domain="example", split="fresh", ids=[0, 3]),
        ]
        questions = [dict(id=3, task="mmlu", answer=3), dict(id=4, task="mmlu", answer=2)]
        a = torch.eye(4)[[2, 1, 3, 3, 1]]
        b = torch.eye(4)[[1, 2, 3, 0, 2]]
        report, _ = score_pair(a, b, torch.eye(4), docs, questions, [0, 1, 2, 3])
        text = report["text"]["fresh"]["overall"]
        self.assertEqual(text["tokens"], 3)
        self.assertEqual(text["source_accuracy"], 1.0)
        self.assertAlmostEqual(text["source_ppl"], 1 + 3 / math.e, places=6)
        self.assertAlmostEqual(text["h64_accuracy"], 1 / 3)
        panel = report["choice"]["mmlu"]
        self.assertEqual((panel["lost"], panel["gained"]), (1, 1))

    def test_routing_overlap_ignores_order(self):
        ids = torch.arange(10).repeat(2, 1)
        other = ids.flip(1)
        other[0, 0] = 11
        self.assertEqual(route_delta(ids, other), dict(tokens=2, shared=19, same_set=1))
