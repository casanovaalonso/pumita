"""Fit-only diagnostics on synthetic gradients. No private inputs."""
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import fit_concentration as fit
sys.path.pop(0)


class FitConcentration(unittest.TestCase):
    def test_sizes_keep_the_same_rank_and_seed(self):
        for n in (16, 64):
            pins = SimpleNamespace(seed=29, n=n, rank=8)
            fit.check_cell(pins, 29, n)
            for other_seed, other_n in ((11, n), (29, 80 - n)):
                with self.assertRaises(ValueError):
                    fit.check_cell(pins, other_seed, other_n)
            pins.rank = 16
            with self.assertRaises(ValueError):
                fit.check_cell(pins, 29, n)

    def test_pool_energy_before_normalizing(self):
        # Unit 1 has squared norm 9, unit 2 has norm squared 1.
        # Equal weighting of unit shares would incorrectly give 50% each.
        g = np.zeros((2, 4, 192))
        g[0, 0, 10], g[1, 1, 191] = 3., -1.
        result = fit.summarize(g)
        self.assertEqual(result["energy"], 10.)
        self.assertAlmostEqual(result["top_one"], .9)
        self.assertEqual(result["top_two"], 1.)
        self.assertAlmostEqual(result["participation"], 100/82)
        self.assertEqual(result["median_unit_top_one"], 1.)
        self.assertEqual(result, fit.summarize(g[::-1, ::-1]))

    def test_uniform_concentrated_and_rescaling(self):
        g = np.ones((3, 16, 192))
        for n in (16, 4, 1):
            g[:, n:] = 0.
            for scale in (.001, -8.):
                result = fit.summarize(scale*g)
                self.assertAlmostEqual(result["top_one"], 1/n)
                self.assertAlmostEqual(result["top_two"], min(1., 2/n))
                self.assertAlmostEqual(result["participation"], n)

    def test_invalid_or_empty_gradient(self):
        for g in (np.ones((2, 16)), np.ones((1, 16, 191)), np.ones((0, 16, 192)),
                  np.ones((1, 1, 192)), np.zeros((2, 16, 192)),
                  np.full((2, 16, 192), np.nan), np.full((2, 16, 192), 1e300)):
            with self.assertRaises(ValueError):
                fit.summarize(g)

    def test_pinned_gradient_for_every_arm_and_unit(self):
        data = np.arange(2*16*192, dtype="<f8").reshape(2, 16, 192)
        units = [SimpleNamespace(layer=k) for k in (3, 18)]
        records = [dict(arms={a: dict(gradient_hash=sha256(g.tobytes()).hexdigest())
                              for a in "BCDE"}) for g in data]
        capture = SimpleNamespace(units=units, matrix=lambda u, n: data[units.index(u), :n])
        report = fit.measure(capture, records, 16)
        self.assertEqual(set(report["layers"]), {"3", "18"})
        self.assertEqual(report["all"]["energy"], float((data*data).sum()))
        with self.assertRaises(ValueError):
            fit.measure(capture, records[:-1], 16)
        records[1]["arms"]["E"]["gradient_hash"] = "0"*64
        with self.assertRaises(ValueError):
            fit.measure(capture, records, 16)
