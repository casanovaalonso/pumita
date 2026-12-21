"""M05 adapter. Synthetic broadcasted tensors expose only the requested rows."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd import pilot_weights as weights
from quant_amd.model import TYPE, PROJS, ffn_key
from quant_amd.sensitivity import Block, Unit


class PilotWeightsTest(unittest.TestCase):
    def setUp(self):
        self.u = Unit(3, Block(211, 63), Block(211, 63), Block(4095, 19))
        self.teacher = {}
        self.control = {}
        self.g = np.ones((16, 192), dtype=float) / 4
        for i, p in enumerate(PROJS):
            key = ffn_key(3, p)
            w, h = (12288, 4096) if p == 'down' else (4096, 12288)
            row = torch.full((w,), i + .5, dtype=torch.bfloat16).view(torch.uint8).numpy()
            raw = np.tile(np.arange(w//64, dtype=np.uint8)[:, None], (1, 18))
            raw[:, :2] = [0, 60]
            self.teacher[key] = SimpleNamespace(data=np.broadcast_to(row, (h, 2*w)), tensor_type=TYPE.BF16)
            self.control[key] = SimpleNamespace(data=np.broadcast_to(raw.ravel(), (h, 18*w//64)),
                                                tensor_type=TYPE.TRELLIS2)

    def test_extract(self):
        unit = weights.extract(self.teacher, self.control, self.u, self.g, np.zeros(4096), 8)
        self.assertEqual(unit.blocks, (63, 63, 19))
        self.assertEqual(unit.original[:, 3].tolist(), [63, 63, 19])
        for i, row in enumerate(unit.rows):
            self.assertEqual(row.dtype, torch.bfloat16)
            self.assertTrue(torch.all(row == i + .5))
        np.testing.assert_array_equal(unit.diagonal, np.full((3, 64), .5))

    def test_reject_invalid_geometry_or_type(self):
        def read(unit):
            weights.extract(self.teacher, self.control, unit, self.g, np.zeros(4096), 8)
        for block in (Block(-1, 63), Block(12288, 63), Block(211, 64), Block(211, -1)):
            with self.assertRaises(ValueError):
                read(Unit(3, block, block, self.u.down))
        down = self.control[ffn_key(3, 'down')]
        down.tensor_type = TYPE.Q4_0
        with self.assertRaises(ValueError):
            read(self.u)
        down.tensor_type = TYPE.TRELLIS2
        down.data = down.data[:, :-1]
        with self.assertRaises(ValueError):
            read(self.u)

    def test_scale_invariance_and_precision(self):
        g = np.random.default_rng(42).standard_normal((16, 192))
        g[:, 64:128] = 0
        d = weights.search_diagonal(g)
        self.assertEqual(d.dtype, np.float32)
        np.testing.assert_array_equal(d[1], 0.)
        np.testing.assert_array_equal(d, weights.search_diagonal(np.ldexp(g, [90]*64 + [0]*64 + [-90]*64)))
        for k in (0, 2):
            ref = np.square(g[:, k*64:k*64+64]).sum(axis=0)
            np.testing.assert_allclose(d[k]/d[k].max(), ref/ref.max(), rtol=2e-7)
        g[:, 0] = 1e-32
        with self.assertRaises(FloatingPointError):
            weights.search_diagonal(g)

    def test_reject_parent_drift_before_parsing(self):
        with patch.object(weights, "file_digest", return_value="0"*64), patch.object(weights, "Model") as read:
            with self.assertRaises(ValueError):
                weights.open_models(Path("BF16"), Path("A0"))
            read.assert_not_called()
