"""Exercise the M05 fit stage without GGUF files or accelerators."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import qwen3_fisher_study as runner
from test_fisher_study import synthetic_capture
from quant_amd.sensitivity import Block, Unit
from evaluation.manifest import digest, file_digest


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.unit = Unit(3, Block(193, 13), Block(193, 13), Block(37, 1))
        self.capture = synthetic_capture(self.unit, np.random.default_rng(42))
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)/"study"
        self.path = ROOT/"experiments/fisher/ablation.json"
        self.kwargs = dict(view=Path("view"), mask=Path("mask"),
                           mask_sha256=self.capture.eligible_units_sha256,
                           capture=Path("cache"), index_sha256="b"*64,
                           teacher=Path("bf16"), parent=Path("a0"), n=16, seed=11, rank=8)
        self.view = dict(fit=list(range(512)), dev=list(range(1024, 1280)))
        self.capture = replace(self.capture, calibration_fit_sha256=digest(self.view["fit"]),
                                _fits={16: digest(self.view["fit"][:16])})
        from quant_amd.units import _manifest
        from hashlib import sha256
        mask_hash = sha256(_manifest(self.capture.units, self.capture.calibration_fit_sha256,
                                     16, 11, self.capture.traces_sha256)).hexdigest()
        self.capture = replace(self.capture, eligible_units_sha256=mask_hash)
        self.kwargs["mask_sha256"] = mask_hash

    def execute(self, capture, path=None):
        with patch.object(runner, "load_view", return_value=self.view), \
             patch.object(runner, "load_capture", return_value=capture):
            return runner.run_study(path or self.path, self.out, **self.kwargs)

    def test_pins_before_weights(self):
        with patch.object(runner, "open_models", side_effect=AssertionError):
            for wrong in (replace(self.capture, seed=29),
                          replace(self.capture, _fits={16: "1"*64}),
                          replace(self.capture, calibration_fit_sha256="2"*64)):
                with self.assertRaises(ValueError):
                    self.execute(wrong)
            self.assertFalse(self.out.exists())

    def test_no_posthoc_controls(self):
        changed = json.loads(self.path.read_bytes())
        changed["local_kl"]["unit_index"] += 1
        new = self.out.parent/"changed.json"
        new.write_text(json.dumps(changed))
        with self.assertRaises(ValueError):
            self.execute(self.capture, new)

    def test_whole_cell_omitted_if_any_rank_too_low(self):
        # Even one deficient unit prevents an unmatched partial pilot.
        self.capture._scores[72, :, :] = 1.
        with patch.object(runner, "open_models", side_effect=AssertionError):
            path = self.execute(self.capture)
        result = json.loads(path.read_bytes())
        self.assertEqual(result["status"], "omitted_rank")
        self.assertEqual(result["deficient_units"], [72])
        self.assertFalse((self.out/"records.jsonl").exists())
        with self.assertRaises(FileExistsError):
            self.execute(self.capture)

    def test_marginal_ranks(self):
        self.capture._scores[23, :, :64] = 1.
        self.capture._inputs[14, :, :128] = 1.
        with patch.object(runner, "open_models", side_effect=AssertionError):
            report = json.loads(self.execute(self.capture).read_bytes())
        self.assertEqual(report["status"], "omitted_rank")
        self.assertEqual(report["deficient_units"], [14, 23])
        self.assertEqual(report["block_ranks"][23]["predictive"][0], 1)
        self.assertEqual(report["block_ranks"][14]["activation"][:2], [1, 1])

    def test_equal_block_rank(self):
        self.capture._scores[6, 8:, 128:] = 0.
        with patch.object(runner, "open_models", side_effect=AssertionError):
            report = json.loads(self.execute(self.capture).read_bytes())
        self.assertEqual(report["deficient_units"], [6])

    def test_cell_commits_only_after_all_units(self):
        def fake_record(teacher, parent, unit, capture, pins):
            return ({"status": "scored", "physical_searches": 36,
                    "arms": {"D": {"accepted": False, "changed_weights": 0},
                             "E": {"accepted": True, "changed_weights": 6}}}, {})
        with patch.object(runner, "open_models", return_value=(None, None)), \
             patch.object(runner, "_record", side_effect=fake_record):
            summary = json.loads(self.execute(self.capture).read_bytes())
        self.assertEqual(summary["status"], "fit_only")
        self.assertEqual(summary["physical_searches"], 160*36)
        self.assertEqual(summary["arms"]["E"]["changed_weights"], 160*6)
        self.assertEqual(summary["records_sha256"], file_digest(self.out/"records.jsonl"))
        self.assertEqual(summary["audit_sha256"], file_digest(self.out/"audit.json"))
        self.assertTrue(summary["materializable"])
        self.assertGreater(summary["peak_working_set_bytes"], 0)

    def test_incomplete_never_gets_summary(self):
        with patch.object(runner, "open_models", return_value=(None, None)), \
             patch.object(runner, "_record", side_effect=ArithmeticError):
            with self.assertRaises(ArithmeticError):
                self.execute(self.capture)
        self.assertFalse((self.out/"summary.json").exists())
