"""M05 checks with synthetic H64 coordinates and fixed 18-byte payloads."""

from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd import ablation
from quant_amd.candidates import CandidateBank
from quant_amd.curvature import score


class FisherAblation(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.g = self.rng.standard_normal((12, 192)) / np.sqrt(12)
        self.signs = (-1, 1, 1)

    def test_metrics(self):
        m = ablation.metrics(self.g, 3, self.signs)
        self.assertEqual(set(m), {"A", "B", "C", "D", "E", "RND", "X", "PERM"})
        f = self.g.T @ self.g
        mask = np.kron(np.eye(3), np.ones((64, 64)))
        w, v = np.linalg.eigh(f)
        r = (v[:, -3:] * w[-3:]) @ v[:, -3:].T
        np.fill_diagonal(r, f.diagonal())
        np.testing.assert_array_equal(m["A"], np.diag(f.diagonal()))
        np.testing.assert_array_equal(m["B"], f * mask)
        np.testing.assert_allclose(m["E"], r, atol=1e-13)
        for arm in ("C", "D", "RND", "X"):
            np.testing.assert_array_equal(m[arm], m["E"] * mask)
        signs = np.repeat(self.signs, 64)
        np.testing.assert_array_equal(m["PERM"], m["E"] * np.outer(signs, signs))
        for matrix in m.values():
            np.testing.assert_array_equal(matrix, matrix.T)
            np.testing.assert_array_equal(matrix.diagonal(), f.diagonal())
            self.assertGreaterEqual(np.linalg.eigvalsh(matrix)[0], -1e-12)

    def test_invalid_inputs(self):
        for signs in [(1, 1, 1), (-1, -1, -1), (0, 1, -1), (1, -1), (True, 1, -1)]:
            with self.assertRaises(ValueError):
                ablation.metrics(self.g, 3, signs)
        for g, rank in [(self.g, 12), (self.g, -1), (self.g, True), (self.g, 2.5),
                        (self.g[:, :64], 3), (np.ones_like(self.g), 1),
                        (self.g * np.nan, 3), (np.zeros_like(self.g), 3)]:
            with self.assertRaises(ValueError):
                ablation.metrics(g, rank, self.signs)

    def raw_banks(self):
        original = self.rng.normal(size=(3, 64))
        banks = {}
        for family in ("direct", "predictive", "random", "activation"):
            codes = self.rng.integers(0, 256, (3, 4, 18), dtype="u1")
            codes[:, 0] = 0
            codes[:, :, :2] = [0, 60]
            errors = self.rng.normal(size=(3, 4, 64))
            errors[:, 0] = original
            removed = (0,) * 3 if family == "direct" else (3,) * 3
            banks[family] = CandidateBank(codes, errors, removed_ranks=removed)
        return banks

    def banks(self, raw=None):
        raw = self.raw_banks() if raw is None else raw
        x = self.rng.normal(size=(20, 192))
        with patch.object(ablation, "build_bank", side_effect=list(raw.values())) as build:
            result = ablation.build_families(SimpleNamespace(rank=3), self.g, x, 11)
        calls = [call.args for call in build.call_args_list]
        self.assertEqual([args[2] for args in calls], ["direct", "projected", "random", "projected"])
        for i, args in enumerate(calls):
            np.testing.assert_array_equal(args[1], self.g if i < 3 else x)
            self.assertEqual(args[3], 11)
        return result

    def evaluate(self, banks):
        return ablation.evaluate(banks, self.g, 3, self.signs,
                                 mask_hash="a"*64, prefix_hash="b"*64)

    def test_bank_identity(self):
        banks = self.banks()
        runs = self.evaluate(banks)
        self.assertEqual(runs["E"].bank_hash, runs["D"].bank_hash)
        self.assertEqual(runs["PERM"].bank_hash, runs["D"].bank_hash)
        self.assertEqual(runs["A"].bank_hash, runs["C"].bank_hash)
        self.assertNotEqual(runs["D"].bank_hash, runs["C"].bank_hash)
        for key in ("mask_hash", "prefix_hash", "gradient_hash", "bank_hash",
                    "original_hash", "scale_hash", "metric_hash", "activation_hash"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ablation.audit(dict(runs, D=replace(runs["D"], **{key: "0" * 64})))
        for change in (dict(evaluations=63), dict(costs=runs["E"].costs[:-1]),
                       dict(candidate_count=5), dict(rank=2), dict(seed=47)):
            with self.assertRaises(ValueError):
                ablation.audit(dict(runs, E=replace(runs["E"], **change)))

    def test_incoherent_records(self):
        runs = self.evaluate(self.banks())
        for key in ("cost", "cross", "delta_s", "error_norm"):
            for value in (float("nan"), float("inf")):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    ablation.audit(dict(runs, E=replace(runs["E"], **{key: value})))
        for change in (dict(cost=-1.), dict(delta_s=1.), dict(error_norm=-1.),
                       dict(changed_weights=193), dict(unique_counts=(1.5, 1, 2))):
            with self.assertRaises(ValueError):
                ablation.audit(dict(runs, E=replace(runs["E"], **change)))
        for arm in ("E", "PERM"):
            with self.assertRaises(ValueError):
                ablation.audit({**runs, arm: replace(runs[arm], cross=runs[arm].cross + 1.)})

    def test_no_bank_substitution(self):
        banks = self.banks()
        with self.assertRaises(ValueError):
            self.evaluate(dict(banks, activation=banks["random"]))
        with self.assertRaises(TypeError):
            banks["activation"] = banks["random"]
        with self.assertRaises(ValueError):
            banks["random"].codes.flags.writeable = True
        self.g[3, 5] += 1
        with self.assertRaises(ValueError):
            self.evaluate(banks)
        for x in (self.g, self.g[:, :64], self.g * np.nan):
            with self.assertRaises(ValueError):
                ablation.build_families(SimpleNamespace(rank=3), self.g, x, 11)

    def test_incompatible_inputs(self):
        banks = self.raw_banks()
        x = banks["activation"]
        for pos in (0, 2):
            codes = x.codes.copy()
            codes[1, :, pos] ^= 1
            with self.assertRaises(ValueError):
                self.evaluate(self.banks(dict(banks, activation=replace(x, codes=codes))))
        errors = x.errors.copy()
        errors[2, 0, 1] += 1
        with self.assertRaises(ValueError):
            self.evaluate(self.banks(dict(banks, activation=replace(x, errors=errors))))
        for family in ("predictive", "activation", "random"):
            bad = replace(banks[family], removed_ranks=(3, 2, 3))
            with self.assertRaises(ValueError):
                self.evaluate(self.banks({**banks, family: bad}))

    def test_cross_under_cancellation(self):
        # A dominant direction nearly orthogonal to the errors leaves small
        # energies, even when individual terms of the dot products are large.
        raw = self.raw_banks()
        errors = self.rng.normal(size=(3, 64))
        directions = self.rng.normal(size=(3, 64))
        for u, e in zip(directions, errors):
            u -= e * ((u @ e) / (e @ e))
        self.g[0] = 10000 * directions.ravel()
        for key, bank in raw.items():
            raw[key] = replace(bank, errors=np.repeat(errors[:, None], 4, axis=1))
        banks = self.banks(raw)
        runs = self.evaluate(banks)
        for arm in ("E", "PERM"):
            self.assertEqual(runs[arm].cross, runs[arm].cost - runs["D"].costs[0])

        # An actually inconsistent independent cross term must still fail.
        def incorrect_cross(bank, matrix):
            from quant_amd.rerank import select
            ix, cost, cross = select(bank, matrix)
            return ix, cost, cross + 1 if matrix[:64, 64:].any() else cross
        with patch.object(ablation, "select", side_effect=incorrect_cross):
            with self.assertRaisesRegex(ArithmeticError, "cross"):
                self.evaluate(banks)

    def test_bad_winner_detected(self):
        banks = self.banks()
        with patch.object(ablation, "select", return_value=((0, 0, 0), 0., 0.)):
            with self.assertRaises(ArithmeticError):
                self.evaluate(banks)

    def test_no_signal_and_unavailable_block_rank(self):
        self.g[:, :64] = 0.
        banks = self.banks()
        with self.assertRaisesRegex(ValueError, "predictive"):
            self.evaluate(banks)
        self.g.fill(0.)
        with self.assertRaisesRegex(ValueError, "no_signal_keep_Q"):
            self.evaluate(banks)

    def test_eval_oracle(self):
        banks = self.banks()
        runs = self.evaluate(banks)
        self.assertEqual(len(runs), 8)
        f = ablation.metrics(self.g, 3, self.signs)["E"]
        errors = banks["predictive"].errors
        expected = [score(errors[range(3), ix].ravel(), f)
                    for ix in product(range(4), repeat=3)]
        run = runs["E"]
        self.assertEqual(tuple(expected), run.costs)
        self.assertEqual(run.evaluations, 64)
        self.assertAlmostEqual(run.delta_s, min(expected) - expected[0])
        self.assertAlmostEqual(run.cost, min(expected))
        self.assertEqual(run.indices, tuple(np.unravel_index(np.argmin(expected), (4,)*3)))
        self.assertEqual(self.evaluate(banks), runs)
