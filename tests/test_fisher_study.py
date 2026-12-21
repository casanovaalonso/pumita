"""M05 one-unit integration. Synthetic weights, traces and provenance fixtures."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd.study import StudyPins, study_unit
from quant_amd.candidates import CandidateUnit
from quant_amd.recipe import development_recipe
from quant_amd.sensitivity import Block, Unit, Draw
from quant_amd.pilot_capture import PilotCapture
from quant_amd.units import _manifest
from qwen3_trellis import levels


def digest(s):
    return sha256(s.encode()).hexdigest()


def synthetic_capture(unit, rng):
    units = tuple(unit if (layer, i) == (3, 0) else
                  Unit(layer, Block(i, 0), Block(i, 0), Block(i, i))
                  for layer in (0, 1, 3, 18, 33) for i in range(32))
    fit = digest("synthetic full fit 512")
    traces = digest("synthetic traces")
    mask = _manifest(units, fit, 16, 11, traces)
    g = rng.normal(size=(160, 16, 192))
    x = rng.normal(size=g.shape)
    x[:, :, 64:128] = x[:, :, :64]
    draws = tuple(Draw(str(i), 128+i, 7, 1/16, digest(str(i))) for i in range(16))
    return PilotCapture(units, 11, sha256(mask).hexdigest(), fit, traces, draws,
                        {16: digest("synthetic fit 16")}, g, x)


class StudyTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.unit = Unit(3, Block(193, 13), Block(193, 13), Block(37, 1))
        self.capture = synthetic_capture(self.unit, rng)
        ref = development_recipe()["local_reference"]
        self.pins = StudyPins(seed=11, n=16, rank=8, fit_sha256=self.capture.fit_hash(16),
                              draws_sha256=self.capture.prefix_hash(16),
                              eligible_units_sha256=self.capture.eligible_units_sha256,
                              calibration_fit_sha256=self.capture.calibration_fit_sha256,
                              parent_sha256=ref["control_sha256"], bf16_sha256=ref["bf16_sha256"])
        original = rng.integers(0, 256, (3, 18), dtype="u1")
        original[:, :2] = np.array([[.25], [.125], [.5]], dtype="<f2").view("u1")
        rows = tuple(torch.tensor(rng.normal(size=w), dtype=torch.bfloat16)
                     for w in (4096, 4096, 12288))
        self.candidate = CandidateUnit(rows, (13, 13, 1), original, np.ones((3, 64)), levels(), 8)

    def study(self, **changes):
        return study_unit(self.unit, self.candidate, self.capture, pins=replace(self.pins, **changes))

    def test_bank_identity(self):
        result = self.study()
        runs = result.runs
        self.assertEqual(runs["E"].bank_hash, runs["D"].bank_hash)
        self.assertIs(result.bank("E"), result.bank("D"))
        self.assertEqual(result.outputs("E"), result.outputs("D"))
        for key in ("mask_hash", "prefix_hash", "scale_hash", "candidate_count"):
            bad = replace(runs["E"], **{key: 5 if key == "candidate_count" else digest("altered")})
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(result, runs=dict(runs, E=bad)).record()

    def test_mask_pins_full_fit_and_draws_pin_prefix(self):
        self.assertNotEqual(self.pins.fit_sha256, self.pins.calibration_fit_sha256)
        self.pins.check(self.capture)
        for bad in (dict(fit_sha256=self.pins.calibration_fit_sha256),
                    dict(calibration_fit_sha256=self.pins.fit_sha256)):
            with self.assertRaises(ValueError):
                replace(self.pins, **bad).check(self.capture)

    def test_v03_bytes_and_budget(self):
        result = self.study()
        expected = self.candidate.original
        np.testing.assert_array_equal(result.payload("A0"), expected)
        record = json.loads(json.dumps(result.record(), allow_nan=False))
        self.assertEqual(record["physical_searches"], 36)
        self.assertEqual(record["numerical_rank"], 16)
        self.assertEqual(record["arms"]["A0"]["searches"], 0)
        self.assertEqual(record["pins"]["draws_sha256"], self.pins.draws_sha256)
        self.assertEqual(len(result.runs), 8)
        for arm, run in result.runs.items():
            item = record["arms"][arm]
            bank = result.bank(arm)
            self.assertEqual(len(bank.codes.tobytes()), 216)
            self.assertEqual(item["searches"], 9)
            self.assertEqual(item["tuples"], 64)
            self.assertEqual(item["fallback_blocks"], 0)
            self.assertEqual(item["accepted"], bool(any(run.indices)))
            self.assertEqual(run.cost, min(run.costs))
            self.assertAlmostEqual(run.delta_s, run.cost - run.costs[0])
            actual = result.payload(arm)
            np.testing.assert_array_equal(actual[:, :2], expected[:, :2])
            self.assertEqual(actual.tobytes(), bytes.fromhex(item["payload_hex"]))
            self.assertEqual(actual.tobytes(), bank.codes[np.arange(3), run.indices].tobytes())
            self.assertEqual(result.outputs(arm), tuple(row[1:].tobytes() for row in bank.codes))

    def test_bad_pins_and_inputs(self):
        for key in ("fit_sha256", "draws_sha256", "eligible_units_sha256", "parent_sha256",
                    "bf16_sha256", "calibration_fit_sha256"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.study(**{key: digest("wrong")})
        for bad in (dict(n=17), dict(rank=16), dict(seed=29), dict(dev_sha256="bad")):
            with self.assertRaises(ValueError):
                self.study(**bad)
        for change in (dict(blocks=(12, 12, 1)), dict(table=-levels()), dict(rank=16)):
            with self.assertRaises(ValueError):
                study_unit(self.unit, replace(self.candidate, **change), self.capture, pins=self.pins)
        self.capture = replace(self.capture, units=())
        with self.assertRaises(ValueError):
            self.study()

    def test_no_signal_and_low_rank(self):
        self.capture._scores.fill(0.)
        result = self.study()
        self.assertEqual(result.record()["status"], "no_signal_keep_Q")
        self.assertFalse(result.runs)
        np.testing.assert_array_equal(result.payload("A0"), self.candidate.original)
        self.capture._scores.fill(1.)
        with self.assertRaises(ValueError):
            self.study()

    def test_activation_alignment_and_reordered_mask(self):
        x = self.capture._inputs
        x[:, :, 64] += 1
        with self.assertRaises(ValueError):
            self.study()
        x[:, :, 64] = x[:, :, 0]
        self.capture = replace(self.capture, units=tuple(reversed(self.capture.units)))
        with self.assertRaises(ValueError):
            self.study()

    def test_fallback_log_and_tampering(self):
        # A rank-eight gate block whose row space contains the original error.
        original_error = self.study().bank("A").errors[0, 0]
        gate = self.capture._scores[self.capture.units.index(self.unit), :, :64]
        gate[0] = original_error
        gate[8:] = 0.
        result = self.study()
        self.assertIsNone(result.outputs("E")[0])
        self.assertEqual(result.record()["physical_searches"], 33)
        self.assertEqual(result.record()["arms"]["D"]["searches"], 6)
        logs = dict(result.searches, predictive=(None, None, None))
        with self.assertRaises(ValueError):
            replace(result, searches=logs).record()

    def test_incoherent_records(self):
        result = self.study()
        for mutation in (dict(error_norm=1.e18), dict(changed_weights=0), dict(unique_counts=(1, 1, 1))):
            runs = dict(result.runs, X=replace(result.runs["X"], **mutation))
            with self.subTest(field=next(iter(mutation))), self.assertRaises(ValueError):
                replace(result, runs=runs).record()
        for mutation in (dict(searches=dict(result.searches, extra=(b"x"*54,))),
                         dict(numerical_rank=0), dict(numerical_rank=17),
                         dict(pins=replace(self.pins, seed=29))):
            with self.subTest(field=next(iter(mutation))), self.assertRaises(ValueError):
                replace(result, **mutation).record()

    def test_invalid_inputs_before_no_signal(self):
        self.capture._scores.fill(0.)
        for bad in (self.pins.fit_sha256, self.pins.calibration_fit_sha256):
            with self.subTest(dev=bad), self.assertRaises(ValueError):
                self.study(dev_sha256=bad)
        self.candidate.rows[0][0] = float("nan")
        with self.assertRaises(ValueError):
            self.study()
