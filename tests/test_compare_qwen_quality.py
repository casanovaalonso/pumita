"""Tiny CPU-only fixtures; no model, torch, SDK or GPU is loaded."""

import importlib.util
import json
import math
import struct
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "compare_qwen_quality", Path(__file__).resolve().parents[1] / "scripts/compare_qwen_quality.py"
)
quality = importlib.util.module_from_spec(spec)
spec.loader.exec_module(quality)


class QualityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tokens = np.array([[0, 0, 1, 0], [1, 1, 0, 1]], dtype="<i4")
        self.corpus = self.root / "eval.i32"
        self.tokens.tofile(self.corpus)
        self.ref = self.root / "ref.bin"
        self.cand = self.root / "cand.bin"
        self.old = self.root / "old.bin"
        for path, probs in ((self.ref, [0.8, 0.2]), (self.cand, [0.6, 0.4]), (self.old, [0.3, 0.7])):
            with path.open("xb") as stream:
                for window in self.tokens:
                    for i in (1, 2):
                        stream.write(struct.pack("<qi2f", i, window[i + 1], *np.log(probs)))
        self.run = self.root / "run.json"
        self.previous_run = self.root / "previous.json"
        for path, rows, model in ((self.run, self.cand, "1" * 64), (self.previous_run, self.old, "2" * 64)):
            receipt = dict(
                passed=True,
                exit=0,
                start=0,
                count=2,
                model="mixed",
                model_sha256=model,
                engine_sha256="3" * 64,
                profile_sha256="4" * 64,
                sdk={"runtime": "5" * 64},
                rows_sha256=quality.digest(rows),
                eval_sha256=quality.digest(self.corpus),
            )
            path.write_text(json.dumps(receipt), encoding="utf-8")
        self.args = Namespace(
            reference=self.ref,
            candidate=self.cand,
            run=self.run,
            corpus=self.corpus,
            reference_sha256=quality.digest(self.ref),
            model_sha256="1" * 64,
            previous=None,
            previous_run=None,
            baseline=None,
            first=1,
            vocab=2,
            window_size=4,
            block_rows=3,
        )

    def test_metrics_and_previous(self):
        self.args.previous, self.args.previous_run = self.old, self.previous_run
        result = quality.measure(self.args)
        metrics = result["metrics"]
        self.assertAlmostEqual(metrics["ppl_reference"], 2.5)
        self.assertAlmostEqual(metrics["ppl_candidate"], 1 / math.sqrt(0.6 * 0.4))
        self.assertAlmostEqual(
            metrics["kl_reference_to_candidate"], 0.8 * math.log(0.8 / 0.6) + 0.2 * math.log(0.2 / 0.4)
        )
        self.assertAlmostEqual(metrics["cosine_centered_logits"], 1)
        self.assertAlmostEqual(result["previous"]["metrics"]["cosine_centered_logits"], -1)
        self.assertAlmostEqual(result["delta_new_minus_previous"]["cosine_centered_logits"], 2)
        self.assertEqual(len(metrics["windows"]), 2)

    def test_normalization_position_size(self):
        original = self.cand.read_bytes()
        for data in (
            original[:-1],
            struct.pack("<q", 99) + original[8:],
            original[:12] + struct.pack("<2f", 0, 0) + original[20:],
        ):
            self.cand.write_bytes(data)
            with self.assertRaises(ValueError):
                quality.compare(self.ref, self.cand, self.tokens, first=1, vocab=2)

    def test_receipt_teacher_and_previous_mismatch(self):
        self.args.reference_sha256 = "f" * 64
        with self.assertRaises(ValueError):
            quality.measure(self.args)
        self.args.reference_sha256 = quality.digest(self.ref)
        self.args.previous, self.args.previous_run = self.old, self.previous_run
        receipt = json.loads(self.previous_run.read_bytes())
        receipt["start"] = 1
        self.previous_run.write_text(json.dumps(receipt), encoding="utf-8")
        with self.assertRaises(ValueError):
            quality.measure(self.args)

    def test_baseline_and_exclusive_cli(self):
        baseline = self.root / "historical.json"
        baseline.write_text(json.dumps(quality.measure(self.args)), encoding="utf-8")
        self.args.baseline = baseline
        self.assertAlmostEqual(quality.measure(self.args)["historical"]["ppl_candidate"], 1 / math.sqrt(0.24))
        output = self.root / "out.json"
        argv = [
            "--reference",
            str(self.ref),
            "--candidate",
            str(self.cand),
            "--run",
            str(self.run),
            "--corpus",
            str(self.corpus),
            "--out",
            str(output),
            "--reference-sha256",
            quality.digest(self.ref),
            "--first",
            "1",
            "--vocab",
            "2",
            "--window-size",
            "4",
            "--baseline",
            str(baseline),
        ]
        quality.main(argv)
        self.assertTrue(output.exists())
        with self.assertRaises(FileExistsError):
            quality.main(argv)


if __name__ == "__main__":
    unittest.main()
