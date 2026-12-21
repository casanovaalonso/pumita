"""Synthetic V02 tests. No model or corpus is required."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from evaluation.score import DocumentScores, score_window


def meta(doc, logits, ids, model="a"):
    return dict(doc_id=doc, rows=list(range(128, 255)), vocab_size=logits.shape[1],
                vocab_sha256="b"*64, ids_sha256=hashlib.sha256(ids.astype("<i4")).hexdigest(),
                model_sha256=model*64, logits_sha256=hashlib.sha256(logits).hexdigest())


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.zeros(256, bool)
        self.mask[128:255] = True
        self.ids = np.arange(256) % 2
        self.p = np.zeros((127, 2), "<f4")
        self.q = self.p.copy()
        self.q[:, 0] = 1

    def test_logits_reference(self):
        p = self.p.astype(float)
        q = np.tile([math.log(3), 0.], (127, 1))
        s = score_window(p, q, self.ids, self.mask)
        self.assertAlmostEqual(s.kl_sum / s.count, .5 * math.log(4/3), places=11)
        shift = np.arange(127)[:, None]
        shifted = score_window(p + shift, q - shift, self.ids, self.mask)
        for key, value in vars(s).items():
            self.assertAlmostEqual(value, getattr(shifted, key), places=11)
        p[:] = [1000, -1000]
        s = score_window(p, p, self.ids, self.mask)
        self.assertEqual(s.kl_sum, 0)
        self.assertEqual(s.candidate_nll_sum, 64 * 2000)
        self.assertEqual((s.top1_agreement, s.teacher_hits, s.candidate_hits), (127, 63, 63))

    def test_numpy_reference(self):
        rng = np.random.default_rng(42)
        p, q = rng.normal(size=(2, 127, 1031)).astype("<f4")
        ids = rng.integers(1031, size=256)
        s = score_window(p, q, ids, self.mask)
        lp, lq = [x - np.logaddexp.reduce(x, axis=1, keepdims=True)
                  for x in (p.astype(float), q.astype(float))]
        self.assertAlmostEqual(s.kl_sum, (np.exp(lp)*(lp-lq)).sum(), delta=1e-9)
        for l, nll in [(lp, s.teacher_nll_sum), (lq, s.candidate_nll_sum)]:
            self.assertAlmostEqual(nll, -l[np.arange(127), ids[129:]].sum(), delta=1e-9)
        self.assertEqual(s.top1_agreement, (p.argmax(1) == q.argmax(1)).sum())

    def test_argmax_before_rounding(self):
        self.q[:] = [0, 1e-20]
        self.assertEqual(score_window(self.p, self.q, self.ids, self.mask).top1_agreement, 0)

    def test_invalid_window(self):
        p, q, ids, mask = self.p, self.q, self.ids, self.mask
        for args in [(p, q[:-1], ids, mask), (p, q[:, :1], ids, mask),
                     (p, q, ids, np.roll(mask, 1)), (p, q, ids, mask.astype(int)),
                     (p, q, ids[:-1], mask), (p, q, ids.astype(float), mask),
                     (p, q, [True] + ids.tolist()[1:], mask),
                     (p, q, ids - 1, mask), (p, q, ids + 1, mask),
                     (p * np.nan, q, ids, mask), (p, q + np.inf, ids, mask)]:
            with self.assertRaises(ValueError):
                score_window(*args)

    def test_array_subclasses_rejected(self):
        class Custom(np.ndarray):
            def argmax(self, *args, **kwargs):
                return 0

        inputs = [self.p, self.q, self.ids, self.mask]
        for i, original in enumerate(inputs):
            for value in (np.ma.array(original, mask=True), original.view(Custom)):
                args = inputs.copy()
                args[i] = value
                with self.subTest(index=i, kind=type(value)), self.assertRaises(ValueError):
                    score_window(*args)
                with self.subTest(index=i, kind=type(value)), self.assertRaises(ValueError):
                    DocumentScores().add("d", *args, meta("d", self.p, self.ids),
                                         meta("d", self.q, self.ids, "c"))

    def test_extreme_metrics_json(self):
        self.ids[:] = 0
        self.p[:] = [1000, -1000]
        self.q[:] = [-1000, 1000]
        for p, q, t, c in [(self.p, self.q, 0, 2000), (self.q, self.p, 2000, 0),
                           (self.q, self.q, 2000, 2000)]:
            book = DocumentScores()
            record = book.add("d", p, q, self.ids, self.mask, meta("d", p, self.ids),
                              meta("d", q, self.ids, "c"))
            metrics = book.metrics()
            json.dumps([record, metrics], allow_nan=False)
            for key, log_value in (("teacher_ppl", t), ("candidate_ppl", c), ("ppl_ratio", c-t)):
                self.assertEqual(metrics["log_" + key], log_value)
                if log_value:
                    self.assertIsNone(metrics[key])
                    self.assertEqual(metrics["ppl_errors"][key],
                                     "fp64_overflow" if log_value > 0 else "fp64_underflow")
                else:
                    self.assertEqual(metrics[key], 1)
                    self.assertNotIn(key, metrics["ppl_errors"])

    def test_metadata_and_duplicates(self):
        ids, p, q = self.ids, self.p, self.q
        a, b = meta("one", p, ids), meta("one", q, ids, "c")
        book = DocumentScores()
        args = ("one", p, q, ids, self.mask)
        with self.assertRaises(ValueError):
            book.metrics()
        for key, bad in dict(doc_id="two", rows=list(range(129, 256)), vocab_size=3,
                             vocab_sha256="d"*64, ids_sha256="b"*64, model_sha256="",
                             logits_sha256="e"*64).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                DocumentScores().add(*args, a, {**b, key: bad})
        with self.assertRaises(ValueError):
            DocumentScores().add(*args, dict(a, vocab_size=3), dict(b, vocab_size=3))
        record = book.add(*args, a, b)
        self.assertEqual(record["teacher_logits_sha256"], a["logits_sha256"])
        with self.assertRaises(ValueError):
            book.add(*args, a, b)
        with self.assertRaises(ValueError):
            book.add("two", *args[1:], dict(a, doc_id="two"), dict(b, doc_id="two", model_sha256="e"*64))
        self.assertEqual(book.metrics()["count"], 127)

    def test_memmap_and_totals(self):
        book = DocumentScores()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "raw"
            self.q.tofile(path)
            q = np.memmap(path, mode="r", dtype="<f4", shape=(127, 2))
            for i in range(1024):
                doc = str(i)
                ids = np.full(256, i % 2)
                book.add(doc, self.p, q, ids, self.mask, meta(doc, self.p, ids), meta(doc, q, ids, "c"))
            del q
        result = book.metrics()
        self.assertEqual(result["count"], 130048)
        self.assertEqual(result["documents"], 1024)
        self.assertAlmostEqual(result["teacher_ppl"], 2, places=12)
        self.assertAlmostEqual(result["candidate_ppl"], 2 * math.cosh(.5), places=12)
        self.assertAlmostEqual(result["ppl_ratio"], math.cosh(.5), places=12)
        self.assertAlmostEqual(result["mean_kl"], math.log(math.cosh(.5)), places=12)
