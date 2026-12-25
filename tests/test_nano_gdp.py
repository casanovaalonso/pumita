"""CPU mathematical checks for the eager GDP teacher, with no vLLM/GPU imports."""

import math
import unittest
from importlib.util import find_spec

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch teacher")

import torch
import torch.nn.functional as F

from scripts.nano_text import gdp as g


def scalar_reference(q, k, v, log_decay, beta):
    """Independent FP64 oracle, one batch/head/token at a time."""
    q, k, v, log_decay, beta = [a.float().numpy().astype(np.float64) for a in (q, k, v, log_decay, beta)]
    batch, length, heads, key_width = q.shape
    state = np.zeros((batch, heads, v.shape[-1], key_width), dtype=np.float64)
    out = np.zeros((batch, length, heads, v.shape[-1]), dtype=np.float64)
    for row in range(batch):
        for head in range(heads):
            for token in range(length):
                s = state[row, head]
                s *= math.exp(log_decay[row, token, head])
                for step in range(k.shape[3]):
                    key = k[row, token, head, step]
                    key = key / math.sqrt(float(key @ key) + 1e-6)
                    old_prediction = s @ key
                    correction = beta[row, token, head, step] * (v[row, token, head, step] - old_prediction)
                    s += np.outer(correction, key)
                query = q[row, token, head]
                query = query / math.sqrt(float(query @ query) + 1e-6)
                out[row, token, head] = (s @ query) / math.sqrt(key_width)
    return out, state


class GDPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_recurrence_matches_independent_fp64_oracle_and_state_is_fp32(self):
        rng = torch.Generator(device="cpu").manual_seed(742)
        q = torch.randn(2, 4, 2, 5, generator=rng).bfloat16()
        k = torch.randn(2, 4, 2, 3, 5, generator=rng).bfloat16()
        v = torch.randn(2, 4, 2, 3, 3, generator=rng).bfloat16()
        decay = -torch.rand(2, 4, 2, generator=rng)
        beta = torch.randn(2, 4, 2, 3, generator=rng).sigmoid()
        expected, expected_state = scalar_reference(q, k, v, decay, beta)
        actual, state = g._recurrent(q, k, v, decay, beta)
        self.assertEqual(state.dtype, torch.float32)
        self.assertEqual(actual.dtype, torch.bfloat16)
        torch.testing.assert_close(actual, torch.tensor(expected).bfloat16(), rtol=0, atol=0)
        np.testing.assert_allclose(state.numpy(), expected_state, rtol=2e-6, atol=2e-7)

    def test_decay_once_and_read_only_after_three_ordered_updates(self):
        q = torch.ones(1, 2, 1, 1, dtype=torch.float32)
        k = torch.ones(1, 2, 1, 3, 1, dtype=torch.float32)
        v = torch.zeros(1, 2, 1, 3, 1, dtype=torch.float32)
        v[0, 0, 0, :, 0] = torch.tensor([1.0, 2.0, 3.0])
        beta = torch.ones(1, 2, 1, 3)
        beta[:, 1] = 0
        decay = torch.full((1, 2, 1), -math.log(2))
        out, state = g._recurrent(q, k, v, decay, beta)
        self.assertAlmostEqual(out[0, 0, 0, 0].item(), 3.0, places=5)
        self.assertAlmostEqual(out[0, 1, 0, 0].item(), 1.5, places=5)
        self.assertAlmostEqual(state.item(), 1.5, places=5)
        reversed_out, _ = g._recurrent(q, k, v.flip(3), decay, beta)
        self.assertAlmostEqual(reversed_out[0, 0, 0, 0].item(), 1.0, places=5)

    def test_normalization_and_query_key_width_scale(self):
        q = torch.tensor([[[[3.0, 0, 0, 0]]]])
        k = torch.tensor([[[[[4.0, 0, 0, 0]]]]])
        v = torch.tensor([[[[[2.0]]]]])
        actual, _ = g._recurrent(q, k, v, torch.zeros(1, 1, 1), torch.ones(1, 1, 1, 1))
        self.assertAlmostEqual(actual.item(), 1.0, places=5)

    def test_causal_conv_tap_order_silu_rounding_and_batch_independence(self):
        x = torch.tensor([[[1.0, 2], [3, 4], [5, 6]], [[9.0, 7], [8, 6], [7, 5]]]).bfloat16()
        weight = torch.tensor([[1.0, 2, 3, 4], [-1.0, 0.5, 2, 3]]).bfloat16()
        expected = torch.empty_like(x)
        for row in range(len(x)):
            for token in range(x.shape[1]):
                accum = torch.zeros(2)
                for tap in range(4):
                    previous = token - (3 - tap)
                    if previous >= 0:
                        accum += x[row, previous].float() * weight[:, tap].float()
                expected[row, token] = F.silu(accum).bfloat16()
        actual = g._causal_conv(x, weight)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(g._causal_conv(x[:, :2], weight), actual[:, :2], rtol=0, atol=0)
        torch.testing.assert_close(g._causal_conv(x[:1], weight), actual[:1], rtol=0, atol=0)

    def test_output_gate_precedes_group_rms_and_preserves_negative_silu(self):
        output = torch.tensor([[[[1.0, 2], [3, 4]]]]).bfloat16()
        gate = torch.tensor([[[2.0, -1, 0.2, 3]]]).bfloat16()
        weight = torch.tensor([1.0, 2, 3, 4]).bfloat16()
        expected = torch.empty((1, 1, 4), dtype=torch.bfloat16)
        for head in range(2):
            value = output[0, 0, head].float() * F.silu(gate[0, 0, head * 2 : head * 2 + 2].float())
            value = value / torch.sqrt(value.square().mean() + 1e-5)
            expected[0, 0, head * 2 : head * 2 + 2] = value * weight[head * 2 : head * 2 + 2].float()
        actual = g._gated_norm(output, gate, weight)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertLess(actual[0, 0, 1].item(), 0)
        self.assertTrue(torch.isfinite(g._gated_norm(torch.zeros_like(output), gate, weight)).all())

    def test_complete_native_shape_bf16_cpu_forward_and_weight_suffix_contract(self):
        sizes = {
            "wq.weight": (3072, 3072),
            "wk.weight": (9216, 3072),
            "wv.weight": (4608, 3072),
            "wo_gate.weight": (1536, 3072),
            "w_beta.weight": (72, 3072),
            "w_decay.weight": (24, 3072),
            "wo.weight": (3072, 1536),
            "q_conv1d.weight": (3072, 4),
            "k_conv1d.weight": (9216, 4),
            "v_conv1d.weight": (4608, 4),
            "decay.A_log": (24,),
            "decay.dt_bias": (24,),
            "o_norm.weight": (1536,),
        }
        requested = []

        def weight(suffix):
            self.assertTrue(suffix.startswith("attention."))
            key = suffix.removeprefix("attention.")
            requested.append(key)
            value = torch.zeros(sizes[key], dtype=torch.bfloat16, device="cpu")
            if key.endswith("conv1d.weight"):
                value[:, -1] = 1
            elif key in ("wq.weight", "wk.weight", "wv.weight"):
                step = 64 if key == "wv.weight" else 128
                value[::step, 0] = 1
            elif key == "wo_gate.weight":
                value[:, 0] = 1
            elif key == "wo.weight":
                value[0, 0] = 1
            elif key == "o_norm.weight":
                value.fill_(1)
            return value

        x = torch.zeros((1, 2, 3072), dtype=torch.bfloat16, device="cpu")
        x[0, 0, 0] = 1
        actual = g.gdp(x, weight)
        self.assertEqual(actual.shape, x.shape)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(actual.device.type, "cpu")
        self.assertTrue(torch.isfinite(actual).all())
        # A single active value is normalized within its 64-value head;
        # epsilon is appreciable at this small recurrent readout amplitude.
        self.assertGreater(actual[0, 0, 0].item(), 6.0)
        self.assertEqual(actual[0, 1, 0].item(), 0)
        self.assertEqual(torch.count_nonzero(actual).item(), 1)
        self.assertEqual(set(requested), set(sizes))
        self.assertEqual(len(requested), len(sizes))

    def test_invalid_input_and_empty_sequence(self):
        with self.assertRaisesRegex(ValueError, "BF16"):
            g.gdp(torch.zeros(1, 1, 3072), lambda _: None)
        with self.assertRaisesRegex(ValueError, "3072"):
            g.gdp(torch.zeros(1, 1, 64, dtype=torch.bfloat16), lambda _: None)
        empty = torch.empty(1, 0, 3072, dtype=torch.bfloat16)
        actual = g.gdp(empty, lambda _: self.fail("An empty sequence must not load weights"))
        self.assertEqual(actual.shape, empty.shape)


if __name__ == "__main__":
    unittest.main()
