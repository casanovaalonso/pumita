"""Check text block numbering, window isolation and per-expert error metrics."""

import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

if find_spec("torch") is None:
    raise unittest.SkipTest("Optional PyTorch teacher")

import torch

from scripts.mistral_sample import compare, output
from scripts.nano_text import capture


class CaptureIntegrationTests(unittest.TestCase):
    def test_sublayer_numbers(self):
        self.assertEqual(
            list(capture.blocks("M-M*EME")), [(0, "M", "-"), (2, "M", "*"), (3, "*", "E"), (5, "M", "E")]
        )

    def test_ragged_windows_reset_and_restore_token_order(self):
        windows = [[1, 2], [3, 4, 5], [6]]
        state = torch.arange(1.0, 7.0).view(6, 1, 1)
        with patch.object(torch.Tensor, "cuda", lambda x: x):
            specs = list(capture.batches(windows, 2))

        def causal(x, w):
            return x.cumsum(dim=1)

        with (
            patch.object(capture, "read", lambda s, *_: s.squeeze(-2)),
            patch.object(capture, "write", lambda s, y, *_: y.unsqueeze(-2)),
        ):
            capture.mix(state, specs, causal, None)
        self.assertEqual(state.flatten().tolist(), [1.0, 3.0, 3.0, 7.0, 12.0, 6.0])

    def test_reference_error(self):
        x = np.array([[-1.0, 1.0], [2.0, -3.0]], dtype="f")
        eye = np.eye(2, dtype="f")
        ref = output(x, (eye, eye))
        self.assertTrue(np.all(np.diag(ref) == 0))
        result = compare(ref, ref * 0.5)
        self.assertAlmostEqual(result["cosine"], 1.0)
        self.assertAlmostEqual(result["relative_l2"], 0.5)
        with self.assertRaises(ValueError):
            compare(ref, np.zeros_like(ref))
