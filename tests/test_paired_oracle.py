"""Compare the two public V05 interfaces with a synthetic, independent reference."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest

from evaluation.decisions import decide
from evaluation.statistics import paired_report

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import paired_oracle as oracle
sys.path.pop(0)


class PairedOracleTests(unittest.TestCase):
    def test_detects_altered_results(self):
        rows, roster = oracle.fixture("superiority")
        raw = paired_report(rows, roster)
        stages = decide(**oracle.project(raw, roster))
        expected = oracle.reference(rows, roster)
        oracle.check(expected, raw, stages)
        for key, corrupt in (
            ("domain weighting", lambda r, d: r["primary"].update(point=.90)),
            ("unpaired bootstrap", lambda r, d: r["product"].update(lower=.0)),
            ("PPL", lambda r, d: r["ppl"].update(upper=1.)),
            ("McNemar", lambda r, d: r["mmlu"]["pairs"]["E-BF16"].update(mcnemar_p=0.)),
            ("permutation", lambda r, d: r["secondary"]["pairs"]["D-X"].update(p=1.)),
            ("Holm", lambda r, d: d["secondary"]["holm_p"].update({"D-C": .75})),
            ("sequence", lambda r, d: d.update(stopped_at="primary")),
            ("exploratory", lambda r, d: r["secondary"].update(exploratory=True)),
            ("gsm count", lambda r, d: r["gsm8k"]["counts"]["E"].update(correct=999)),
            ("mmlu count type", lambda r, d: r["mmlu"]["counts"]["E"].update(invalid=False)),
            ("extra status", lambda r, d: r["gsm8k"]["counts"]["A0"].update(other=0)),
            ("missing documents", lambda r, d: r.update(documents={})),
            ("wrong subject", lambda r, d: r["mmlu"]["strata"].update(art=4)),
            ("missing diagnostics", lambda r, d: d.pop("diagnostics")),
            ("diagnostic role", lambda r, d: d["diagnostics"]["perm"].update(kind="confirmatory")),
            ("confirmation type", lambda r, d: d.update(confirmatory=0)),
            ("exploratory type", lambda r, d: r["product"].update(exploratory=0)),
            ("unexpected scope", lambda r, d: d.update(scope="confirmatory")),
        ):
            r, d = deepcopy(raw), deepcopy(stages)
            corrupt(r, d)
            with self.subTest(key=key), self.assertRaises(AssertionError):
                oracle.check(expected, r, d)

    def test_public_contracts(self):
        for case, (verdict, stop) in oracle.CASES.items():
            with self.subTest(case=case):
                rows, roster = oracle.fixture(case)
                expected = oracle.reference(rows, roster)
                result = paired_report(reversed(rows), roster)
                stages = decide(**oracle.project(result, roster))
                oracle.check(expected, result, stages, case)
                self.assertEqual((stages["sequence"], stages["stopped_at"]), (verdict, stop))

    def test_overlapping_stops(self):
        rows, roster = oracle.fixture("marginal")
        roster["bytes"]["E"] += 1
        raw = paired_report(rows, roster)
        result = decide(**oracle.project(raw, roster))
        self.assertEqual(raw["primary"]["point"], .98)
        self.assertGreaterEqual(raw["primary"]["upper"], 1.)
        self.assertEqual(result["product"]["decision"], "rejected")
        self.assertEqual(result["sequence"], "inconclusive")
        self.assertEqual(result["stopped_at"], "primary")
        self.assertTrue(result["secondary"]["exploratory"])

    def test_exact_mixed_sign_tail(self):
        rows, roster = oracle.fixture("mixed")
        _, exact = oracle.reference(rows, roster)
        # All eight signs agree, or one of the three smallest terms flips.
        self.assertEqual(exact["D-X"], 8/256)
