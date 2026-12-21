"""Small independent CPU controls for the five-stage AMD optimizer."""

import itertools
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd.artifact import scale_rows
from quant_amd.model import TYPE, Model, PROJS, decode_blocks, mlp, norm, reverse_pairs
from quant_amd.finetune import backward, batches, loss_and_seed
from quant_amd.sequential import corrected_weight
from quant_amd.fisher import allocate, distortion, q4_blocks
from quant_amd.joint import fit_scales
from qwen3_trellis import gguf


class Tiny:
    device = "cpu"
    depth = 2

    def __init__(self):
        self.head = torch.randn(13, 5)
        self.gamma = torch.randn(5)
        self.matrices = [torch.randn(5, 5) for _ in range(self.depth)]

    def weight(self, key, rows=slice(None)):
        return self.head[rows] if key == "output.weight" else self.gamma

    def logits(self, x):
        return norm(x, self.gamma) @ self.head.T

    def layer(self, x, i, gains, observe=None):
        return x + (x @ self.matrices[i]).tanh() * gains["up"]


class OptimizerControls(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_streamed_kl_gradient(self):
        model = Tiny()
        x = torch.randn(2, 7, 5)
        target = torch.randn(2, 7, 13).log_softmax(-1)
        params = [{"up": torch.ones(5, requires_grad=True)} for _ in range(2)]
        saved = []
        for i, p in enumerate(params):
            saved.append(x.detach())
            x = model.layer(x, i, p)
        reference = (
            F.kl_div(model.logits(x).log_softmax(-1), target, log_target=True, reduction="sum") / 14
        )
        grads = torch.autograd.grad(reference, [p["up"] for p in params])
        loss, seed = loss_and_seed(model, x.detach(), target)
        backward(model, saved, seed, params)
        self.assertAlmostEqual(loss, reference.item(), places=6)
        for p, g in zip(params, grads):
            torch.testing.assert_close(p["up"].grad, g)

    def test_asymmetric_regression(self):
        for count in (5, 18):
            w = torch.randn(4, 9, dtype=torch.float64)
            x = torch.randn(count, 9, dtype=w.dtype)
            target = torch.randn(count, 4, dtype=w.dtype)
            v = corrected_weight(w, x, target)
            ridge = 0.05 * x.square().sum() / 9
            residual = (x @ v.T - target).T @ x + ridge * (v - w)
            torch.testing.assert_close(residual, torch.zeros_like(residual), atol=1e-10, rtol=0)
            torch.testing.assert_close(corrected_weight(w, x, x @ w.T), w)

    def test_microbatches_and_fisher_seed(self):
        x = torch.randn(5, 7, 5, requires_grad=True)
        params = [{"up": torch.ones(5, requires_grad=True)} for _ in range(2)]
        model = Tiny()
        gold = torch.randint(0, 13, (5, 7))
        ce = F.cross_entropy(model.logits(x).flatten(0, 1), gold.flatten(), reduction="sum")
        _, seed = loss_and_seed(model, x.detach(), labels=gold)
        torch.testing.assert_close(torch.autograd.grad(ce, x)[0], seed)
        target = torch.randn(5, 7, 13).log_softmax(-1)

        def prefix(z, saved):
            for i, p in enumerate(params):
                saved.append(z.detach())
                z = model.layer(z, i, p)
            return z

        ref = (
            F.kl_div(
                model.logits(prefix(x, [])).log_softmax(-1),
                target,
                log_target=True,
                reduction="sum",
            )
            / 35
        )
        expected = torch.autograd.grad(ref, [p["up"] for p in params])
        parts = list(batches(x, tokens=14))
        self.assertEqual([len(x[s]) for s in parts], [2, 2, 1])
        for s in parts:
            saved = []
            _, seed = loss_and_seed(model, prefix(x[s], saved), target[s])
            backward(model, saved, seed * (len(x[s]) / len(x)), params)
        for p, g in zip(params, expected):
            torch.testing.assert_close(p["up"].grad, g)

    def test_diagonal_fisher(self):
        x, g = torch.randn(3, 5, 7), torch.randn(3, 5, 4)
        w = torch.randn(4, 7, requires_grad=True)
        a, b = torch.randn_like(w), torch.randn_like(w)
        grads = [torch.autograd.grad(((z @ w.T) * dy).sum(), w)[0] for z, dy in zip(x, g)]
        fisher = torch.stack(grads).square().mean(0)
        expected = [(fisher * (w - y).square()).sum().item() for y in (a, b)]
        np.testing.assert_allclose(distortion(x, g, w, a, b), expected, rtol=1e-6)
        scores = {"a": -5.0, "b": 2.0, "c": 1.0, "d": 8.0}
        for budget in range(11):
            actual = allocate(scores, budget, 3)
            best = max(
                sum(scores[k] for k in group)
                for n in range(budget // 3 + 1)
                for group in itertools.combinations(scores, n)
            )
            self.assertEqual(sum(scores[k] for k in actual), best)

    def test_wire_formats(self):
        w = torch.randn(8, 128)
        w[0] = 0
        packed = q4_blocks(w).numpy()
        np.testing.assert_array_equal(packed, gguf.quantize(w.numpy(), TYPE.Q4_0))
        decoded = Model.decode(type("Host", (), {"device": "cpu"})(), packed, TYPE.Q4_0)
        np.testing.assert_array_equal(decoded.numpy(), gguf.dequantize(packed, TYPE.Q4_0))
        raw = torch.randint(0, 256, (8, 18), dtype=torch.uint8)
        raw[:, :2] = torch.ones(8, 1, dtype=torch.float16).view(torch.uint8)
        table = torch.randn(4096)
        values = decode_blocks(raw, table, reverse_pairs("cpu"))
        for r in range(len(raw)):
            s = 0
            for j in range(64):
                code = (raw[r, 2 + j // 4].item() >> (2 * (j % 4))) & 3
                s = ((s << 2) | code) & 4095
                self.assertEqual(values[r, j], table[s])
        scaled = scale_rows(raw.numpy(), TYPE.TRELLIS2, np.full(8, 0.875))
        np.testing.assert_array_equal(raw.numpy()[:, 2:], scaled[:, 2:])
        with self.assertRaises(ValueError):
            scale_rows(raw.numpy(), TYPE.TRELLIS2, np.full(8, np.nan))

    def test_joint_objective(self):
        x = torch.randn(128, 64)
        w = {k: torch.randn(64, 64) / 8 for k in PROJS}
        kinds = dict.fromkeys(PROJS, TYPE.Q4_0)
        y = mlp(x, {k: v * 1.03 for k, v in w.items()}, kinds)
        gains = fit_scales(x, y, w, kinds, 4, 0.008)
        for p in PROJS:
            self.assertTrue(np.any(gains[p] != 1))
        adjusted = {
            k: (v.reshape(64, 2, 32) * torch.tensor(gains[k])[..., None]).reshape_as(v)
            for k, v in w.items()
        }
        self.assertLess((mlp(x, adjusted, kinds) - y).norm(), (mlp(x, w, kinds) - y).norm())


if __name__ == "__main__":
    unittest.main()
