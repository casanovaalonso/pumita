import math
from pathlib import Path
import tempfile
import unittest

from evaluation.moe_arc import metrics, predictions, prepare, read_scores, verify_prefix, write_input


class TestArc(unittest.TestCase):
    def setUp(self):
        self.doc = prepare(dict(id="test", question="Why?", answerKey="2",
                                choices=dict(label=["1", "3", "2"], text=["é", "abc", "z"])))

    def test_default_scoring_mode(self):
        from evaluation.moe_arc import parse_args
        self.assertEqual(parse_args(["results"]).mode, "direct")

    def test_wire_choices(self):
        self.assertEqual(self.doc["gold"], 2)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "in"
            write_input(path, [self.doc])
            def u(n):
                return n.to_bytes(4, "little")
            prompt = b"Question: Why?\nAnswer:"
            self.assertEqual(path.read_bytes(), u(1) + u(len(prompt)) + prompt + u(3)
                             + u(3) + b" \xc3\xa9" + u(4) + b" abc" + u(2) + b" z")

    def test_character_normalization_and_ties(self):
        # Both byte counts and adding the delimiter to lengths would pick the first choice.
        self.assertEqual(predictions(self.doc, [-1, -2.5, -1]), dict(acc=0, acc_norm=1))
        for bad in ([-1], [0, math.nan, 0], [0, 0, math.inf], [1, 0, 0]):
            with self.assertRaises(ValueError):
                predictions(self.doc, bad)

    def test_score_alignment(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw"
            good = "0 0 -1 4 5\n0 1 -2 4 6\n0 2 -3 4 7\n"
            path.write_text(good)
            fingerprint, rows = read_scores(path, [self.doc])
            self.assertEqual(rows[0]["ll"], [-1, -2, -3])
            path.write_text(good.replace("4 7", "4 8"))
            self.assertNotEqual(read_scores(path, [self.doc])[0], fingerprint)
            for bad in (good[:11], good.replace("0 1", "0 2"), good + good):
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    read_scores(path, [self.doc])

    def test_prefix_parity(self):
        baseline = ("ids", [dict(ll=[-1, -2, -3])])
        self.assertAlmostEqual(verify_prefix([self.doc], baseline,
                                            ("ids", [dict(ll=[-1.01, -2, -3])])), 0.01)
        for bad in (("bad", baseline[1]), ("ids", [dict(ll=[-1.2, -2, -3])]),
                    ("ids", [dict(ll=[-1, -2, -1.5])])):
            with self.assertRaises(ValueError):
                verify_prefix([self.doc], baseline, bad)

    def test_paired_metrics(self):
        rows = [dict(gold=0, q4km=dict(acc=i), trellis2=dict(acc=j)) for i, j in [(0, 1), (1, 1)]]
        self.assertEqual(metrics(rows, "acc"), dict(q4km=0.5, trellis2=0, delta=-0.5,
                                                   q4km_only=1, trellis2_only=0, agreement=0.5))


if __name__ == "__main__":
    unittest.main()
