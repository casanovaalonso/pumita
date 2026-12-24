import sys
import unittest
import tempfile
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
from qwen_task_report import paired
from qwen_task_report import compare, encode, record, VOCAB


def examples(correct):
    return [dict(id=str(i), task="mmlu", answer=0, correct=flag,
                 prediction=0 if flag else 1) for i, flag in enumerate(correct)]


class ReportTest(unittest.TestCase):
    def test_receipts_and_panel_digest(self):
        sample = dict(id="mmlu:0", task="mmlu", tokens=[1, 2, 3], choices=[4, 5, 6, 7], answer=0)
        raw = encode(sample)
        expected = sha256(raw).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root/"inputs.jsonl"
            path.write_bytes(raw)
            for name in ("stq", "h64", "mixed"):
                folder = root/name
                folder.mkdir()
                run = encode(dict(schema=1, engine_sha256="common", model_sha256=name,
                                  inputs_sha256=expected, max_context=512, count=1, vocab=VOCAB))
                (folder/"run.json").write_bytes(run)
                key = sha256(run).hexdigest()
                rows = encode(record(sample, [-2., -3., -4., -5.], key))
                (folder/"scores.jsonl").write_bytes(rows)
                (folder/"complete.json").write_bytes(encode(dict(
                    run_sha256=key, count=1, scores_sha256=sha256(rows).hexdigest())))
            with self.assertRaisesRegex(ValueError, "Unregistered"):
                compare(path, root)
            with patch("qwen_task_report.EXPANDED_SHA", expected):
                result = compare(path, root)
                self.assertEqual(result["comparisons"]["stq_to_mixed"]["mmlu"]["wins"], 0)
                (root/"mixed/scores.jsonl").write_bytes(b"")
                with self.assertRaisesRegex(ValueError, "Incomplete"):
                    compare(path, root)

    def test_matched(self):
        rows = examples([True, True, False, False])
        new = examples([False, True, True, True])
        result = paired(rows, new)["mmlu"]
        self.assertEqual((result["wins"], result["losses"]), (2, 1))
        self.assertEqual(result["difference_pp"], 25)
        self.assertEqual(result["mcnemar_exact_p"], 1.)
        self.assertEqual(result["reference_accuracy"], .5)
        self.assertEqual(result["candidate_accuracy"], .75)
        self.assertEqual(paired(rows, rows)["mmlu"]["ci95_pp"], [0., 0.])

    def test_direction(self):
        result = paired(examples([False]*8), examples([True]*8))["mmlu"]
        self.assertAlmostEqual(result["mcnemar_exact_p"], 2/256)
        self.assertEqual(result["ci95_pp"], [100., 100.])

    def test_unpaired(self):
        a = examples([False, True])
        for b in (a[::-1], a[:1], [], [a[0], a[1] | dict(answer=1)]):
            with self.assertRaises(ValueError):
                paired(a, b)
