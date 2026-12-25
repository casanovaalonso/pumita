"""Caldera score_top=0 reader and full-vocabulary quality checks."""
import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
from qwen_bf16_metrics import compare


class Quality(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = self.root/"ref"
        self.test = self.root/"test"
        self.tokens = np.array([[0, 0, 1, 0], [1, 1, 0, 1]])
        for path, p in ((self.ref, [.8, .2]), (self.test, [.5, .5])):
            with path.open("xb") as f:
                for window in self.tokens:
                    for i in (1, 2):
                        f.write(struct.pack("<qi2f", i, window[i+1], *np.log(p)))

    def score(self):
        return compare(self.ref, self.test, self.tokens, first=1, vocab=2, block_rows=3)

    def test_explicit_direction_and_ppl(self):
        out = self.score()
        self.assertEqual(out["positions"], 4)
        self.assertAlmostEqual(out["ppl_reference"], 2.5)
        self.assertAlmostEqual(out["ppl_candidate"], 2.)
        self.assertAlmostEqual(out["kl_reference_to_candidate"], .8*math.log(1.6)+.2*math.log(.4))
        self.assertEqual(out["top1_agreement"], 1.)
        self.assertEqual(len(out["windows"]), 2)
        self.test.write_bytes(self.ref.read_bytes())
        self.assertEqual(self.score()["kl_reference_to_candidate"], 0.)

    def test_wrong_rows(self):
        data = self.test.read_bytes()
        for bad in (data[:-1], data + b"x", data[40:]+data[:40],
                    struct.pack("<q", 3)+data[8:], data[:12]+struct.pack("<f", math.nan)+data[16:],
                    data[:12]+bytes(8)+data[20:]):
            self.test.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.score()


class ReceiptQuality(Quality):
    def setUp(self):
        super().setUp()
        import json
        from qwen_bf16_metrics import digest
        from serve_qwen_h64 import DIGESTS, MODEL_SIZE, SDK_DLLS
        self.corpus = self.root/"eval.i32"
        self.tokens.astype("<i4").tofile(self.corpus)
        self.folders = {}
        for model, pack, size in (("h64", DIGESTS["model"], MODEL_SIZE),
                                  ("stq", "68764eee99973f03d2e5a1a52f89d29207b8abf6f7c2b84c7f9f8319d48b8703", 28514016766)):
            folder = self.root/model
            folder.mkdir()
            (folder/"rows.bin").write_bytes(self.test.read_bytes())
            record = dict(passed=True, exit=0, model=model, bytes=size, model_sha256=pack,
                          engine_sha256="1"*64, profile_sha256=DIGESTS["control"], sdk=SDK_DLLS,
                          eval_sha256=digest(self.corpus), rows_sha256=digest(folder/"rows.bin"), start=0, count=2)
            (folder/"run.json").write_text(json.dumps(record), encoding="utf-8")
            self.folders[model] = folder

    def compare_runs(self):
        from qwen_bf16_metrics import compare_runs
        return compare_runs(self.ref, self.folders["h64"], self.folders["stq"], self.corpus,
                            first=1, vocab=2, window_size=4)

    def test_receipt_success(self):
        from qwen_bf16_metrics import digest
        result = self.compare_runs()
        self.assertEqual(result["teacher_rows"], digest(self.ref))
        self.assertEqual(result["windows"], [0, 1])
        self.assertEqual(result["h64"]["positions"], 4)
        self.assertIn("Not established", result["reference_provenance"])
        self.assertEqual(result["paired_intervals"]["windows"], 2)
        self.assertEqual(result["paired_intervals"]["metrics"]["ppl_h64_over_stq"]["estimate"], 1.)
        self.assertEqual(result["h64"]["score_hash"], digest(self.folders["h64"]/"rows.bin"))

    def test_optional_mixed_pack(self):
        import json
        from qwen_bf16_metrics import compare_runs, digest
        folder = self.root/"mixed"
        folder.mkdir()
        (folder/"rows.bin").write_bytes(self.test.read_bytes())
        pack = self.root/"candidate.basalt"
        pack.write_bytes(b"synthetic third model")
        path = folder/"run.json"
        rec = json.loads((self.folders["h64"]/"run.json").read_bytes())
        rec.update(model="mixed", model_sha256=digest(pack), bytes=pack.stat().st_size)
        path.write_text(json.dumps(rec))
        def evaluate():
            return compare_runs(self.ref, self.folders["h64"], self.folders["stq"], self.corpus,
                                first=1, vocab=2, window_size=4, mixed=folder, mixed_pack=pack)
        for record in evaluate()["mixed_vs"].values():
            self.assertEqual(record["metrics"]["ppl_mixed_over_control"]["estimate"], 1.)
            self.assertEqual(record["metrics"]["kl_reference_to_candidate"]["estimate"], 0.)
        path.write_text(json.dumps(dict(rec, engine_sha256="b"*64)))
        with self.assertRaises(ValueError):
            evaluate()
        path.write_text(json.dumps(rec))
        pack.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            evaluate()

    def test_receipt_failures(self):
        import json
        path = self.folders["stq"]/"run.json"
        original = json.loads(path.read_bytes())
        for key, bad in (("passed", False), ("passed", 1), ("exit", 1), ("exit", False),
                         ("model", "h64"), ("bytes", 1), ("model_sha256", "0"*64),
                         ("engine_sha256", "2"*64), ("engine_sha256", "invalid"),
                         ("profile_sha256", "0"*64), ("sdk", {}), ("eval_sha256", "0"*64),
                         ("rows_sha256", "0"*64), ("start", True), ("start", 1), ("count", 0)):
            with self.subTest(field=key, bad=bad):
                path.write_text(json.dumps(dict(original, **{key: bad})), encoding="utf-8")
                with self.assertRaises(ValueError):
                    self.compare_runs()
        path.write_text(json.dumps(original), encoding="utf-8")
        rows = self.folders["stq"]/"rows.bin"
        rows.write_bytes(rows.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            self.compare_runs()

    def test_reference_and_corpus_failures(self):
        original = self.ref.read_bytes()
        self.ref.write_bytes(original[:-1])
        with self.assertRaises(ValueError):
            self.compare_runs()
        self.ref.write_bytes(original)
        self.corpus.write_bytes(self.corpus.read_bytes()+b"x")
        with self.assertRaises(ValueError):
            self.compare_runs()

    def test_cli_and_exclusive_output(self):
        import json
        from qwen_bf16_metrics import main
        out = self.root/"report.json"
        argv = ["--reference", str(self.ref), "--h64", str(self.folders["h64"]),
                "--stq", str(self.folders["stq"]), "--corpus", str(self.corpus), "--out", str(out),
                "--first", "1", "--vocab", "2", "--window-size", "4"]
        main(argv)
        self.assertEqual(json.loads(out.read_bytes())["stq"]["positions"], 4)
        before = out.read_bytes()
        with self.assertRaises(FileExistsError):
            main(argv)
        self.assertEqual(out.read_bytes(), before)


class PairedIntervals(unittest.TestCase):
    def test_matches_reference_algorithm_and_deterministic(self):
        from qwen_bf16_metrics import paired_intervals
        fields = ("nll_candidate", "kl_reference_to_candidate", "top1_agreement")
        a = [dict(zip(fields, row)) for row in ((1.2, .3, .8), (2., .1, .7), (1.7, .4, .9))]
        b = [dict(zip(fields, row)) for row in ((1., .2, .9), (1.8, .2, .8), (2., .2, .8))]
        result = paired_intervals(a, b, draws=301)
        self.assertEqual(result, paired_intervals(a, b, draws=301))
        self.assertEqual((result["seed"], result["draws"], result["windows"], result["confidence"]),
                         (9070, 301, 3, .95))
        self.assertIsNone(result["warning"])
        indices = np.random.default_rng(9070).integers(3, size=(301, 3))
        for field in fields:
            diff = np.array([x[field]-y[field] for x, y in zip(a, b)])
            estimate, boot = diff.mean(), diff[indices].mean(axis=1)
            name = field
            if field == "nll_candidate":
                name, estimate, boot = "ppl_h64_over_stq", np.exp(estimate), np.exp(boot)
            lo, hi = np.quantile(boot, [.025, .975])
            self.assertEqual(result["metrics"][name], dict(estimate=estimate, lo=lo, hi=hi))

    def test_single_window_and_rejections(self):
        from qwen_bf16_metrics import paired_intervals
        row = dict(nll_candidate=1., kl_reference_to_candidate=.2, top1_agreement=.9)
        result = paired_intervals([row], [row], draws=5)
        self.assertIn("One window", result["warning"])
        for metric in result["metrics"].values():
            self.assertEqual(metric["lo"], metric["estimate"])
            self.assertEqual(metric["hi"], metric["estimate"])
        for a, b, kwargs in (([], [], {}), ([row], [], {}), ([{}], [row], {}),
                             ([dict(row, nll_candidate=float("nan"))], [row], {}),
                             ([row], [row], {"draws": 0}), ([row], [row], {"seed": -1}),
                             ([row], [row], {"draws": True})):
            with self.subTest(a=a, b=b, kwargs=kwargs), self.assertRaises(ValueError):
                paired_intervals(a, b, **kwargs)
