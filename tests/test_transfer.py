"""M03 independent synthetic transfer checks, CPU only."""
from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd.sensitivity import (Block, Draw, Fragment, GradientBank, Unit,
                                   _checksum, _manifest)
from quant_amd.transfer import curve

UNIT = Unit(0, *[Block(0, 0)] * 3)


def bank(raw, group, mutate=None):
    draws = [Draw(f"{group}{i}", 128, 0, 1 / len(raw),
                  hashlib.sha256(f"{group}{i}".encode()).hexdigest()) for i in range(len(raw))]
    if mutate:
        draws[0] = replace(draws[0], **mutate)
    draws = tuple(draws)
    manifest = _manifest(11, draws)
    parts = tuple(Fragment(UNIT, p, draws, "H64", values, _checksum(UNIT, p, manifest, values))
                  for p, values in zip(("gate", "up", "down"), np.split(raw, 3, 1)))
    return GradientBank(11, draws, parts)


def correlated(sign=1):
    raw = np.eye(256, 192) * 16
    raw[0, 0] = 32
    raw[0, 64] = sign * 32
    raw[64, 64] = 0
    return raw


class Transfer(unittest.TestCase):
    def test_inversion_and_pairing(self):
        fit, dev = bank(correlated(), "f"), bank(correlated(-1), "d")
        result = curve(fit, dev, UNIT, sizes=(256,), ranks=(1,), replicates=100)
        row = result["points"][0]["trials"][0]
        self.assertEqual(row["dimension"], 1)
        self.assertAlmostEqual(row["angles_dev"][0], np.pi / 2)
        self.assertAlmostEqual(row["fit"]["low"], 0)
        self.assertAlmostEqual(row["fit"]["perm"], 8)
        self.assertAlmostEqual(row["dev"]["low"], 8)
        self.assertAlmostEqual(row["dev"]["perm"], 0)
        self.assertGreater(row["dev"]["low_minus_random"]["mean"], 0)
        self.assertEqual(row["dev"]["low_minus_perm"]["ci95"][0], 0)
        # Repeated documents by value (distinct identities) give zero bootstrap spread.
        fixed = bank(np.repeat(correlated()[:1], 256, axis=0), "d")
        row = curve(fit, fixed, UNIT, sizes=(256,), ranks=(1,), replicates=100)["points"][0]["trials"][0]
        for name in ("low_minus_random", "low_minus_perm"):
            delta = row["dev"][name]
            np.testing.assert_allclose(delta["ci95"], [delta["mean"]]*2)

    def test_nested_and_omissions(self):
        raw = np.random.default_rng(42).standard_normal((512, 192))
        dev = np.random.default_rng(77).standard_normal((256, 192))
        report = curve(bank(raw, "f"), bank(dev, "d"), UNIT, replicates=100)
        self.assertEqual([p["n"] for p in report["points"]], [16, 64, 256, 512])
        for point in report["points"]:
            n = point["n"]
            f = raw[:n].T @ raw[:n] / n
            self.assertEqual(point["rank"], min(n, 192))
            self.assertAlmostEqual(point["effective_rank"], f.trace()**2 / (f*f).sum())
            np.testing.assert_allclose(point["spectrum"], np.linalg.eigvalsh(f)[::-1], atol=1e-12)
            self.assertEqual(point["omitted"], [16, 32] if n == 16 else [])
        self.assertIn("angles_double", report["points"][-1]["trials"][0])

    def test_tied_cut_and_paired_bootstrap(self):
        raw = correlated()
        held = raw.copy()
        # Two rows have opposite cross interactions of equal magnitude.
        held[64, [0, 64]] = 32, -32
        point = curve(bank(raw, "f"), bank(held, "d"), UNIT, sizes=(256,),
                      ranks=(1, 2), replicates=1000, seed=3)["points"][0]
        self.assertEqual(point["trials"][1]["status"], "tied_cut_keep_diagonal")
        self.assertEqual(point["trials"][0]["dev_status"], "tied_cut_keep_diagonal")
        delta = point["trials"][0]["dev"]["low_minus_perm"]
        counts = np.zeros(256)
        counts[[0, 64]] = -8, 8
        indexes = np.random.default_rng(3).integers(256, size=(1000, 256))
        np.testing.assert_allclose(delta["ci95"], np.quantile(counts[indexes].sum(1), [.025, .975]))
        self.assertAlmostEqual(delta["mean"], 0.)

    def test_degenerate_subspace(self):
        raw = correlated()
        raw[63, 63] = 0
        # The null plane has two dimensions and is independent of basis choice.
        point = curve(bank(raw, "f"), bank(-raw, "d"), UNIT, sizes=(256,),
                      ranks=(1,), replicates=50)["points"][0]
        trial = point["trials"][0]
        self.assertEqual(trial["dimension"], 2)
        np.testing.assert_allclose(trial["angles_dev"], [0, 0], atol=1e-7)
        self.assertAlmostEqual(trial["fit"]["perm"], 4)

    def test_zero_and_flat(self):
        for raw, status, rank in ((np.zeros((256, 192)), "no_signal_keep_Q", 0),
                                  (np.eye(256, 192), "flat_keep_diagonal", 192)):
            point = curve(bank(raw, "f"), bank(raw, "d"), UNIT, sizes=(256,))["points"][0]
            self.assertEqual(point["status"], status)
            self.assertEqual(point["rank"], rank)
            self.assertEqual(point["trials"], [])

    def test_leaks_and_invalid_grids(self):
        raw = correlated()
        fit = bank(raw, "f")
        for mutation in ({"document_id": "f1"}, {"document_id": "d1"},
                         {"prefix_sha256": fit.sample_ids[-1].prefix_sha256},
                         {"weight": 1.0}):
            with self.assertRaises(ValueError):
                curve(fit, bank(raw, "d", mutation), UNIT, sizes=(16,))
        with self.assertRaises(ValueError):
            curve(fit, bank(raw[:255], "d"), UNIT, sizes=(16,))
        for sizes, ranks in (((True,), (1,)), ((16, 16), (4,)), ((300,), (1,)),
                             ((16,), (False,)), ((16,), (0,)), ((), (1,))):
            with self.assertRaises(ValueError):
                curve(fit, bank(raw, "d"), UNIT, sizes=sizes, ranks=ranks)
