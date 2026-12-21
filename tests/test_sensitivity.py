"""M03 checks with synthetic CPU inputs only."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest
import json

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from amd_q2 import rotate
from quant_amd.model import Model, PROJS, TYPE, mlp
from quant_amd.sensitivity import Block, Prefix, Unit, collect, observer
from qwen3_calibrate import norm
from qwen3_joint import unrotate

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
from fisher64 import HEAD, WEIGHTS, log_probs, predictive_fisher, tiny
sys.path.pop(0)


class Teacher(Model):
    depth = 1
    device = "cpu"

    def __init__(self):
        rng = torch.Generator().manual_seed(7)

        def random(rows):
            return torch.randn(rows, 128, generator=rng, dtype=torch.double) / 8

        self.inputs = random(5)
        self.matrices = {p: random(128) for p in PROJS}
        self.head = random(5)
        self.scale = random(1)[0]

    def embedding(self, ids):
        return self.inputs[ids]

    def layer(self, x, i, gains=None, observe=None):
        # Earlier positions also affect the selected output.
        return mlp(x, self.matrices, dict.fromkeys(PROJS, TYPE.F32),
                   gains, observe).cumsum(1)

    def weight(self, key, rows=slice(None)):
        return self.head[rows] if key == "output.weight" else self.scale

    def logits(self, x):
        return norm(x, self.scale) @ self.head.T


UNIT = Unit(0, Block(2, 1), Block(1, 0), Block(4, 1))
PREFIXES = [Prefix(str(i), (np.arange(256) + i) % 5) for i in range(4)]


class Sensitivity(unittest.TestCase):
    def test_fragment_validates_and_tracks_unit(self):
        second = replace(UNIT, up=Block(9, 1))
        bank = collect(Teacher(), PREFIXES, [UNIT, second], 11)
        self.assertIs(bank.fragment(second, "gate"), bank.fragments[3])
        with self.assertRaises(ValueError):
            replace(bank, seed=29).fragment(second, "down")
        with self.assertRaises(ValueError):
            bank.fragment(UNIT, "other")

    def test_shared_draws(self):
        bank = collect(Teacher(), PREFIXES, [UNIT], 11)
        gate, up, down = bank.fragments
        self.assertEqual(gate.sample_ids, down.sample_ids)
        self.assertEqual(gate.sample_ids, up.sample_ids)
        self.assertEqual(len(collect(Teacher(), PREFIXES[:1] * 16, [UNIT], 11).sample_ids), 1)
        for corrupted in (replace(down, values=down.values[::-1]),
                          replace(down, sample_ids=down.sample_ids[::-1]),
                          replace(down, basis="native"),
                          replace(down, checksum=gate.checksum), up):
            with self.assertRaises(ValueError):
                replace(bank, fragments=(gate, up, corrupted)).matrix(UNIT)
        small = collect(Teacher(), PREFIXES[:2], [UNIT], 11)
        np.testing.assert_allclose(small.matrix(UNIT), bank.matrix(UNIT)[:2] * np.sqrt(2))

    def test_scores_against_full_weight_gradients(self):
        teacher = Teacher()
        bank = collect(teacher, PREFIXES, [UNIT], 29)
        rng = np.random.default_rng(29)
        for w in teacher.matrices.values():
            w.requires_grad_()
        for prefix, draw, row in zip(PREFIXES, bank.sample_ids, bank.matrix(UNIT), strict=True):
            self.assertTrue(128 <= draw.position <= 254)
            self.assertEqual(draw.position, rng.integers(128, 255))
            self.assertEqual(draw.weight, .25)
            self.assertEqual(draw.document_id, prefix.document_id)
            x = teacher.embedding(prefix.tokens[None, :draw.position+1])
            y = teacher.logits(teacher.layer(x, 0))[:, -1]
            cdf = y.detach().softmax(-1)[0].numpy().cumsum()
            self.assertEqual(draw.label, np.searchsorted(cdf, rng.random()))
            score = y.log_softmax(-1)[0, draw.label]
            gradients = torch.autograd.grad(score, tuple(teacher.matrices.values()))
            for p, grad, actual in zip(PROJS, gradients, np.split(row, 3)):
                block = getattr(UNIT, p)
                expected = rotate(grad)[block.row].view(-1, 64)[block.block]
                np.testing.assert_allclose(actual, expected.numpy() / 2, atol=1e-13)

    def test_invalid_inputs(self):
        for prefixes, units in (([], [UNIT]), (PREFIXES, []), (PREFIXES, [UNIT, UNIT]),
                                ([Prefix("x", [-1]*256)], [UNIT]),
                                ([Prefix("x", [0]*255)], [UNIT]),
                                (PREFIXES, [replace(UNIT, layer=1)]),
                                (PREFIXES, [replace(UNIT, gate=Block(0, 2))]),
                                (PREFIXES, [replace(UNIT, up=Block(-1, 0))])):
            with self.assertRaises(ValueError):
                collect(Teacher(), prefixes, units, 11)

    def test_exact_labels_m02(self):
        report = synthetic_report()
        self.assertLess(report["exact"], 1e-6)
        self.assertEqual(len(report["sampling"]), 12)


def synthetic_report():
    inputs = np.array([[1., 1.], [-.5, 1.2], [1.4, -.7], [.8, .2]])
    logits, jac = tiny(inputs, WEIGHTS)
    probs = np.exp(log_probs(logits))
    weights = {}
    for p, w in zip(PROJS, np.split(WEIGHTS, 3)):
        matrix = torch.zeros(64, 64, dtype=torch.double)
        shape = (2, 3) if p == "down" else (3, 2)
        matrix[:shape[0], :shape[1]] = torch.tensor(w.reshape(shape))
        weights[p] = matrix
    units = [Unit(0, Block(i, 0), Block(i, 0), Block(i % 2, 0)) for i in range(3)]
    rows = []
    raw = []
    for x, q, j in zip(inputs, probs, jac):
        for label, prob in enumerate(q):
            captures = {}
            z = torch.zeros(1, 1, 64, dtype=torch.double)
            z[0, 0, :2] = torch.tensor(x)
            h = mlp(z.requires_grad_(), weights, dict.fromkeys(PROJS, TYPE.F32),
                    observe=observer(units, captures)(0))
            scores = torch.tensor(HEAD) @ h[0, 0, :2]
            scores.log_softmax(-1)[label].backward()
            parts = []
            for p in PROJS:
                values = torch.stack([captures[u, p] for u in units])
                native = unrotate(values)
                parts.append((native[:2, :3] if p == "down" else native[:, :2]).flatten())
            row = torch.cat(parts).numpy()
            np.testing.assert_allclose(row, j[label] - q @ j, atol=1e-14)
            raw.append(row)
            rows.append(row * np.sqrt(prob / len(inputs)))
    expected = predictive_fisher(logits, jac)
    error = np.linalg.norm(np.array(rows).T @ rows - expected) / np.linalg.norm(expected)
    scores = np.array(raw).reshape(len(inputs), len(HEAD), -1)
    sampling = []
    for seed in (11, 29, 47):
        rng = np.random.default_rng(seed)
        samples = []
        for n in (16, 64, 256, 512):
            while len(samples) < n:
                i = len(samples) % len(inputs)
                samples.append(scores[i, rng.choice(len(HEAD), p=probs[i])])
            g = np.array(samples) / np.sqrt(n)
            relative = np.linalg.norm(g.T @ g - expected) / np.linalg.norm(expected)
            sampling.append(dict(seed=seed, n=n, relative=float(relative)))
    return dict(case="M02 four synthetic prefixes cycled, relative Frobenius error",
                exact=float(error), sampling=sampling)


if __name__ == "__main__":
    print(json.dumps(synthetic_report(), indent=2))
