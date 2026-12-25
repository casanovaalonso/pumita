"""Check routing and packed expert aggregation with small CPU matrices."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch teacher")

import torch

from pumita.adapters.mistral5_nano._native import dequantize_mxfp4
from scripts.nano_text.moe import expert_sum, route


class NanoMoETests(unittest.TestCase):
    def test_bias_selects_but_does_not_weight(self):
        params = {
            "gate.weight": torch.arange(-6, 6).float().view(12, 1),
            "router_biases": torch.tensor([2.0, -2.0] + [0.0] * 10),
            "routed_expert_down_proj.weight": torch.tensor([[2.0]]),
        }
        z, ids, weights = route(torch.ones(1, 1), params.__getitem__)
        self.assertEqual(z.item(), 2.0)
        self.assertEqual(ids.tolist(), [[0, *range(11, 2, -1)]])
        values = torch.tensor([-6, *range(5, -4, -1)]).float().sigmoid()
        torch.testing.assert_close(weights[0], 3.16 * values / values.sum())

    def test_scatter_with_gaps_and_multiple_groups(self):
        rng = np.random.default_rng(42)
        params, decoded = {}, {}
        ids = torch.tensor([[511, 0], [4, 511], [0, 9], [9, 4]])
        for i in ids.unique().tolist():
            decoded[i] = []
            for role in ["w1", "w2"]:
                k = f"experts.{i}.{role}."
                raw = rng.integers(0, 256, (32, 16), dtype="uint8")
                scale = rng.integers(121, 124, (32, 1), dtype="uint8")
                params[k + "weight"] = torch.from_numpy(raw)
                params[k + "weight_scale"] = torch.from_numpy(scale)
                decoded[i].append(torch.from_numpy(dequantize_mxfp4(raw, scale)).bfloat16())
        x = torch.from_numpy(rng.standard_normal((4, 32))).bfloat16()
        factors = torch.tensor([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8], [0.45, 0.55]])
        expected = []
        for row, indices, gains in zip(x, ids, factors, strict=True):
            result = torch.zeros(32)
            for i, g in zip(indices, gains, strict=True):
                up, down = decoded[i.item()]
                h = (torch.tanh((up @ row).float() / 16) * 16).bfloat16().clamp_min(0).square()
                result += g * (down @ h).float()
            expected.append(result)
        y = expert_sum(x, ids, factors, params.__getitem__)
        torch.testing.assert_close(y, torch.stack(expected).bfloat16(), atol=0.002, rtol=0.01)

        spans = [slice(0, 1), slice(1, 3), slice(3, 4)]
        with patch("scripts.nano_text.moe.F.linear", wraps=torch.nn.functional.linear) as gemm:
            grouped = expert_sum(x, ids, factors, params.__getitem__, spans=spans)
            self.assertEqual(len(gemm.call_args_list), 16)
            self.assertTrue(all(call.args[0].shape[0] == 1 for call in gemm.call_args_list))
        torch.testing.assert_close(grouped, y, atol=0.002, rtol=0.01)

    def test_partition_must_cover_all_rows_once(self):
        for spans in ([slice(0, 1)], [slice(0, 2), slice(1, 2)], [slice(0, 2, 2)]):
            with self.assertRaises(ValueError):
                expert_sum(
                    torch.zeros(2, 32),
                    torch.zeros(2, 1, dtype=torch.long),
                    torch.ones(2, 1),
                    None,
                    spans=spans,
                )
