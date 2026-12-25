"""CPU-only sparse-MQA fixtures; no model checkpoint or GPU is loaded."""

import math
import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch teacher")

import torch

from scripts.nano_text import attention as a


class NanoAttentionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.weights = {
            "attention.wq.weight": torch.zeros((4096, 3072), dtype=torch.bfloat16, device="cpu"),
            "attention.wk.weight": torch.zeros((256, 3072), dtype=torch.bfloat16, device="cpu"),
            "attention.wv.weight": torch.zeros((256, 3072), dtype=torch.bfloat16, device="cpu"),
            "attention.wo.weight": torch.zeros((3072, 4096), dtype=torch.bfloat16, device="cpu"),
        }
        # Every query head gets feature 0; all share the SAME K/V projection.
        for head in range(16):
            cls.weights["attention.wq.weight"][head * 256, 0] = 1
            cls.weights["attention.wo.weight"][head, head * 256] = 1
        cls.weights["attention.wk.weight"][0, 0] = 1
        cls.weights["attention.wv.weight"][0, 1] = 1

    @classmethod
    def tearDownClass(cls):
        cls.weights.clear()
        torch.set_num_threads(cls.threads)

    def inputs(self, batch=1, length=3):
        x = torch.zeros((batch, length, 3072), dtype=torch.bfloat16, device="cpu")
        x[:, :, 0] = torch.arange(1, length + 1, dtype=torch.float32)
        x[:, :, 1] = 2 ** torch.arange(1, length + 1, dtype=torch.float32)
        return x

    def test_scale_causal_mqa_and_pre_residual(self):
        x = self.inputs()
        original = x.clone()
        calls = []

        def w(name):
            calls.append(name)
            return self.weights[name]

        actual = a.attention(x, w)
        expected = torch.zeros_like(x)
        for t in range(3):
            scores = torch.arange(1, t + 2, dtype=torch.float64) * (t + 1) / math.sqrt(256)
            value = (
                (scores.softmax(0) * 2 ** torch.arange(1, t + 2, dtype=torch.float64))
                .sum()
                .to(torch.bfloat16)
            )
            expected[0, t, :16] = value
        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(actual.shape, x.shape)
        self.assertTrue(torch.equal(x, original))
        self.assertEqual(set(calls), set(self.weights))
        self.assertEqual(len(calls), 4)
        self.assertTrue(torch.equal(actual[0, 0, :16], torch.full((16,), 2, dtype=torch.bfloat16)))

    def test_prefix_independence_and_batch_isolation(self):
        x = self.inputs(batch=2)
        y = a.attention(x, self.weights.__getitem__)
        x[0, 2, :] = -11
        x[1, :, :] = 7
        changed = a.attention(x, self.weights.__getitem__)
        self.assertTrue(torch.equal(y[0, :2], changed[0, :2]))
        single = a.attention(x[:1, :2], self.weights.__getitem__)
        self.assertTrue(torch.equal(single[0], y[0, :2]))
        self.assertFalse(torch.equal(changed[1], y[1]))

    def test_maximum_window_constant_values(self):
        x = torch.zeros((1, 256, 3072), dtype=torch.bfloat16, device="cpu")
        x[0, :, 0] = torch.arange(256, dtype=torch.float32) % 3 + 1
        x[0, :, 1] = 1
        actual = a.attention(x, self.weights.__getitem__)
        self.assertTrue(torch.equal(actual[0, :, :16], torch.ones((256, 16), dtype=torch.bfloat16)))
        self.assertEqual(torch.count_nonzero(actual[0, :, 16:]).item(), 0)

    def test_reject_invalid_geometry_or_original_weights(self):
        for shape, dtype in (
            ((1, 257, 3072), torch.bfloat16),
            ((1, 0, 3072), torch.bfloat16),
            ((0, 2, 3072), torch.bfloat16),
            ((1, 2, 8), torch.bfloat16),
            ((1, 2, 3072), torch.float32),
            ((2, 3072), torch.bfloat16),
        ):
            with self.subTest(shape=shape, dtype=dtype):
                with self.assertRaises(ValueError):
                    a.attention(torch.empty(shape, dtype=dtype, device="cpu"), self.weights.__getitem__)
        with self.assertRaises(ValueError):
            a.attention(self.inputs(), lambda name: torch.empty((1,), dtype=torch.bfloat16, device="cpu"))
        with self.assertRaises(ValueError):
            a.attention(
                self.inputs(),
                lambda name: torch.empty(self.weights[name].shape, dtype=torch.float32, device="cpu"),
            )


if __name__ == "__main__":
    unittest.main()
