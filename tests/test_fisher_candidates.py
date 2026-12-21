"""M04 synthetic CPU controls. No model or Vulkan device required."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd.candidates import CandidateUnit, build_bank, direction, h64
from quant_amd.curvature import score
# gguf-py installs a different "tests" package and tools has its own reference.py.
sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
from dispatch import optimal
from trellis import decode, inverse, transform
sys.path.pop(0)


class CandidateTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        rows = tuple(torch.tensor(rng.integers(-32, 33, n) / 32, dtype=torch.bfloat16)
                     for n in (128, 128, 192))
        original = rng.integers(0, 256, (3, 18), dtype="u1")
        original[:, :2] = np.array([[.25], [.375], [.5]], "<f2").view("u1")
        table = (rng.integers(-16, 17, 4096) / 16).astype("<f4")
        diagonal = rng.integers(1, 9, (3, 64)).astype("<f4")
        self.unit = CandidateUnit(rows, (1, 1, 2), original, diagonal, table, rank=3)
        self.g = rng.normal(size=(8, 192))

    def test_h64_inner_product(self):
        for row in self.unit.rows:
            x = row.float().numpy()[None, :]
            y = np.roll(x, 7)
            rotated = h64(row)
            np.testing.assert_array_equal(rotated, transform(x)[0])
            np.testing.assert_array_equal(inverse(rotated[None]), x)
            self.assertAlmostEqual(rotated @ h64(torch.tensor(y[0], dtype=torch.bfloat16)),
                                   x[0] @ y[0], places=12)

    def test_search_log_at_encoder_boundary(self):
        from quant_amd.ablation import build_families
        from quant_amd import candidates
        from unittest.mock import patch

        calls = []
        def append_search(family, block, proposals):
            calls.append((family, block, proposals))
            self.assertEqual(len(calls), encoder.call_count)

        with patch.object(candidates, "_encode", wraps=candidates._encode) as encoder:
            banks = build_families(self.unit, self.g, self.g[::-1], 11, on_search=append_search)
        expected = [(family, i, banks[family].codes[i, 1:].tobytes())
                    for family in ("direct", "predictive", "random", "activation")
                    for i in range(3)]
        self.assertEqual(calls, expected)
        self.assertTrue(all(type(data) is bytes and len(data) == 54 for _, _, data in calls))
        zeros = replace(self.unit, rows=tuple(torch.zeros_like(row) for row in self.unit.rows),
                        table=np.zeros_like(self.unit.table))
        calls.clear()
        with patch.object(candidates, "_encode", side_effect=AssertionError):
            build_families(zeros, self.g, self.g[::-1], 11, on_search=lambda *row: calls.append(row))
        self.assertEqual(calls, [(family, i, None) for family, i, _ in expected])

    def test_scale_bytes(self):
        u = self.unit
        bank = build_bank(u, self.g, "direct", 11)
        np.testing.assert_array_equal(bank.codes[:, 0], u.original)
        np.testing.assert_array_equal(bank.codes[:, :, :2], np.repeat(u.original[:, None, :2], 4, 1))
        for i, block in enumerate(u.blocks):
            w = transform(u.rows[i].float().numpy()[None]).reshape(-1, 64)[block]
            q = decode(bank.codes[i], u.table)[2]
            np.testing.assert_array_equal(bank.errors[i], q - w)
            targets = w + np.array([-.5, .25, .5])[:, None] * (q[0] - w)
            scale = u.original[i, :2].view("<f2")[0]
            _, expected = optimal(targets, [scale]*3, u.diagonal[i], u.table)
            np.testing.assert_array_equal(bank.codes[i, 1:], expected)
        self.assertFalse(bank.codes.flags.writeable or bank.errors.flags.writeable)

    def test_no_candidate_inflation(self):
        u = replace(self.unit, diagonal=np.zeros((3, 64)))
        bank = build_bank(u, self.g, "direct", 11)
        self.assertEqual(bank.codes.shape, (3, 4, 18))
        self.assertEqual(bank.unique_counts, (2, 2, 2))
        self.assertFalse(bank.codes[:, 1:, 2:].any())
        self.assertEqual(bank.changed_weights((0, 0, 0)), 0)
        self.assertGreater(bank.changed_weights((1, 1, 1)), 0)

    def test_directions(self):
        e = np.arange(64, dtype=float)
        g = np.diag(np.arange(1., 65))
        projected = direction(e, g, "projected", 3, np.random.default_rng(0))
        np.testing.assert_allclose(projected[-3:], 0., atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(projected), np.linalg.norm(e))
        self.assertIsNone(direction(np.eye(64)[-1], g, "projected", 3, np.random.default_rng(0)))
        v = direction(e, g, "random", 3, np.random.default_rng(11))
        self.assertAlmostEqual(np.linalg.norm(v), np.linalg.norm(e))
        np.testing.assert_array_equal(v, direction(e, g, "random", 3, np.random.default_rng(11)))
        self.assertFalse(np.allclose(v, direction(e, g, "random", 3, np.random.default_rng(29))))

    def test_fallbacks(self):
        u = replace(self.unit, rows=tuple(torch.zeros_like(row) for row in self.unit.rows),
                    table=np.zeros_like(self.unit.table))
        for mode in ("direct", "projected", "random"):
            bank = build_bank(u, self.g, mode, 11)
            self.assertEqual(bank.fallbacks, (True, True, True))
            self.assertEqual(bank.unique_counts, (1, 1, 1))
            self.assertEqual(bank.changed_weights((1, 2, 3)), 0)
        full = np.tile(np.eye(64), (1, 3))
        for mode in ("projected", "random"):
            bank = build_bank(replace(self.unit, rank=64), full, mode, 11)
            self.assertEqual(bank.fallbacks, (True, True, True))
            self.assertEqual(bank.unique_counts, (1, 1, 1))

    def test_roundoff_not_renormalized(self):
        rng = np.random.default_rng(42)
        e = np.full(64, 100.)
        g = rng.normal(size=(64, 64))
        for mode in ("projected", "random"):
            with self.subTest(mode=mode):
                self.assertIsNone(direction(e, g, mode, 64, rng))
        self.assertIsNone(direction(e * 100, e[None], "projected", 1, rng))

    def test_rank_deficient_projection(self):
        g = np.zeros((8, 64))
        g[:, 0] = 1.
        e = np.ones(64)
        expected = e.copy()
        expected[0] = 0.
        expected *= np.sqrt(64 / 63)
        for rank in (3, 64):
            with self.subTest(rank=rank):
                v = direction(e, g, "projected", rank, np.random.default_rng(0))
                np.testing.assert_allclose(v, expected, atol=1e-12)
        gradients = np.hstack((g, np.eye(8, 64), np.zeros_like(g)))
        for mode, counts in (("projected", (1, 3, 0)), ("random", (3, 3, 3)), ("direct", (0, 0, 0))):
            bank = build_bank(self.unit, gradients, mode, 11)
            self.assertEqual(bank.removed_ranks, counts)

    def test_no_signal_preserves_original_at_selection(self):
        from quant_amd.rerank import select
        for mode in ("direct", "random"):
            with self.subTest(mode=mode):
                bank = build_bank(self.unit, self.g * 0, mode, 11)
                expected = build_bank(self.unit, self.g, mode, 11)
                np.testing.assert_array_equal(bank.codes, expected.codes)
                self.assertEqual(select(bank, np.zeros((192, 192)))[0], (0, 0, 0))

    def test_uniform_invalid_scale_bytes(self):
        bank = build_bank(self.unit, self.g, "direct", 11)
        for scale in (0., -1., np.nan, np.inf):
            codes = bank.codes.copy()
            codes[1, :, :2] = np.array([scale], dtype="<f2").view("u1")
            with self.subTest(scale=scale), self.assertRaises(ValueError):
                replace(bank, codes=codes)

    def test_seed_controls(self):
        def codes(mode, seed):
            return build_bank(self.unit, self.g, mode, seed).codes

        a = codes("random", 11)
        np.testing.assert_array_equal(a, codes("random", 11))
        self.assertFalse(np.array_equal(a, codes("random", 29)))
        np.testing.assert_array_equal(codes("projected", 11), codes("projected", 29))
        self.assertFalse(np.array_equal(codes("direct", 11), codes("projected", 11)))

    def test_invalid_inputs(self):
        u = self.unit
        for bad in (replace(u, blocks=(2, 2, 2)), replace(u, blocks=(0, 1, 2)), replace(u, rank=65),
                    replace(u, original=np.zeros_like(u.original)),
                    replace(u, diagonal=-u.diagonal), replace(u, table=u.table * np.nan)):
            with self.assertRaises(ValueError):
                build_bank(bad, self.g, "direct", 11)
        with self.assertRaises(ValueError):
            build_bank(u, self.g[:, :-1], "projected", 11)

    def test_original_retained(self):
        from quant_amd.rerank import select
        f = self.g.T @ self.g
        for mode in ("direct", "projected", "random"):
            bank = build_bank(self.unit, self.g, mode, 11)
            indices, cost, _ = select(bank, f)
            selected = bank.errors[np.arange(3), indices].ravel()
            original = bank.errors[:, 0].ravel()
            self.assertLessEqual(score(selected, f), score(original, f) + 1e-10)
            self.assertAlmostEqual(cost, score(selected, f), places=10)

    def test_tie_prefers_original(self):
        from quant_amd.rerank import select
        bank = build_bank(self.unit, self.g, "direct", 11)
        self.assertEqual(select(bank, np.zeros((192, 192)))[0], (0, 0, 0))
