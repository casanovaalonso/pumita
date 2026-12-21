"""V05 synthetic oracles. No model or dataset inputs."""
import itertools
import math
import unittest

from evaluation.statistics import holm, kl_decision, mcnemar_exact, paired_report


def fixture():
    docs = dict(a="prose_en", b="math_en", c="code", d="prose_es", e="prose_es")
    lock = dict(text=docs, mmlu=dict(f="algebra", g="algebra", h="history"),
                gsm8k=dict(i="gsm8k", j="gsm8k"), bytes=dict(E=10, A0=10))
    rows = []
    for arm, kl in dict(BF16=0, E=.95, D=1, C=2, RND=2, X=2, A0=1).items():
        for doc in docs:
            rows.append(dict(arm=arm, id=doc, count=127, kl_sum=127*kl,
                             candidate_nll_sum=127*(2 if arm == "E" else 3)))
    for arm in ("BF16", "E", "A0"):
        for key in "fghij":
            rows.append(dict(arm=arm, id=key, status="correct"))
    return rows, lock


class StatisticsTests(unittest.TestCase):
    def test_inconclusive(self):
        self.assertEqual(kl_decision(.97, .92, 1.01), "inconclusive")
        self.assertEqual(kl_decision(.98, .92, 1), "inconclusive")
        self.assertEqual(kl_decision(.98, .92, .99), "approved")
        self.assertEqual(kl_decision(.99, .99, .99), "inconclusive")
        self.assertEqual(kl_decision(1.02, 1, 1.05), "inconclusive")
        self.assertEqual(kl_decision(1.02, 1.01, 1.05), "rejected")
        for args in ((1, 2, 1), (float("nan"), 1, 2), (-1, 0, 2)):
            with self.assertRaises(ValueError):
                kl_decision(*args)

    def test_exact_and_holm(self):
        for n in range(10):
            sums = [sum(bits) for bits in itertools.product((0, 1), repeat=n)]
            for k in range(n+1):
                p = sum(abs(2*x-n) >= abs(2*k-n) for x in sums)/len(sums)
                self.assertEqual(mcnemar_exact(k, n-k), p)
        self.assertGreater(mcnemar_exact(1050, 998), .1)
        self.assertGreater(mcnemar_exact(2048, 0), 0)
        self.assertEqual(holm([.03, .01, .04]), [.06, .03, .06])
        self.assertEqual(holm([.8, .8]), [1, 1])
        with self.assertRaises(ValueError):
            holm([2])
        with self.assertRaises(ValueError):
            mcnemar_exact(False, 3)

    def test_complete_pairs(self):
        rows, lock = fixture()
        for broken in (rows[1:], rows[:-1], rows+[rows[0]], rows+[dict(rows[0], id="z")],
                       [dict(rows[0], count=126)]+rows[1:],
                       [dict(rows[0], kl_sum=float("inf"))]+rows[1:],
                       rows[:-1]+[dict(rows[-1], status="infrastructure_error")]):
            with self.assertRaises(ValueError):
                paired_report(broken, lock)
        for r in rows:
            if r["arm"] == "D" and "kl_sum" in r:
                r["kl_sum"] = 0
        with self.assertRaises(ValueError):
            paired_report(rows, lock)

    def test_equal_domain_means_and_resampling(self):
        rows, lock = fixture()
        for r in rows:
            if r["id"] == "d" and r["arm"] == "D":
                r["kl_sum"] *= 9
            if r["id"] == "f" and r["arm"] == "E":
                r["status"] = "incorrect"
            if r["id"] in "ij" and r["arm"] == "E":
                r["status"] = "invalid" if r["id"] == "i" else "truncated"
        result = paired_report(rows, lock)
        self.assertEqual(result, paired_report(reversed(rows), lock))
        primary = result["primary"]
        self.assertAlmostEqual(primary["point"], .95/2)
        self.assertAlmostEqual(primary["lower"], .95/3)
        self.assertAlmostEqual(primary["upper"], .95)
        self.assertAlmostEqual(result["ppl"]["point"], math.exp(-1))
        m = result["mmlu"]["pairs"]["E-A0"]
        self.assertEqual((m["wins"], m["losses"]), (0, 1))
        self.assertAlmostEqual(m["point"], -100/3)
        self.assertAlmostEqual(m["lower"], -200/3)
        self.assertEqual(m["upper"], 0)
        self.assertEqual(m["decision"], "inconclusive")
        self.assertEqual(result["gsm8k"]["pairs"]["E-A0"]["decision"], "rejected")
        self.assertEqual(result["gsm8k"]["counts"]["E"]["correct"], 0)
        self.assertEqual(result["product_decision"], "rejected")
        self.assertTrue(result["secondary"]["exploratory"])

    def test_reversal_and_order(self):
        rows, lock = fixture()
        result = paired_report(rows, lock)
        self.assertEqual(result["product_decision"], "approved")
        self.assertFalse(result["secondary"]["exploratory"])
        self.assertEqual(result["secondary"]["decision"], "inconclusive")
        for r in rows:
            if r["arm"] == "E" and "kl_sum" in r:
                r["kl_sum"] = 127*1.1
        lock["bytes"]["E"] += 1
        result = paired_report(rows, lock)
        self.assertEqual(result["primary"]["decision"], "rejected")
        self.assertTrue(result["product"]["exploratory"])
        self.assertEqual(result["same_bytes"], False)

    def test_exact_kl_margin(self):
        rows, lock = fixture()
        for r in rows:
            if "kl_sum" in r and r["arm"] != "BF16":
                r["kl_sum"] = 2107 if r["arm"] == "E" else 2150
        primary = paired_report(rows, lock)["primary"]
        self.assertEqual((primary["point"], primary["decision"]), (.98, "approved"))

    def test_exploratory_guardrails(self):
        rows, lock = fixture()
        for r in rows:
            if r["arm"] == "D":
                r["kl_sum"] = 10
        r = paired_report(rows, lock)
        self.assertTrue(r["product_exploratory"])
        self.assertTrue(r["secondary"]["exploratory"])

    def test_exact_task_margin(self):
        rows, lock = fixture()
        rows = [r for r in rows if r["id"] in lock["text"]]
        # Fixed outcome per MMLU subject makes the bootstrap interval degenerate.
        lock["mmlu"] = {f"m{i}": f"rare{i}" if i < 20 else "common" for i in range(1000)}
        lock["gsm8k"] = {f"x{i}": "gsm8k" for i in range(100)}
        for arm in ("BF16", "A0", "E"):
            for key, group in lock["mmlu"].items():
                outcome = "incorrect" if arm == "E" and group != "common" else "correct"
                rows.append(dict(id=key, arm=arm, status=outcome))
            for key in lock["gsm8k"]:
                outcome = "incorrect" if arm == "E" and key == "x0" else "correct"
                rows.append(dict(id=key, arm=arm, status=outcome))
        report = paired_report(rows, lock)
        m = report["mmlu"]["pairs"]["E-A0"]
        self.assertEqual((m["lower"], m["upper"], m["decision"]), (-2, -2, "approved"))
        g = report["gsm8k"]["pairs"]["E-A0"]
        self.assertEqual((g["lower"], g["decision"]), (-3, "approved"))

    def test_secondary_reversals(self):
        rows, lock = fixture()
        for i in range(19):
            key = f"copy{i}"
            lock["text"][key] = list(lock["text"].values())[i % 4]
            rows.extend([dict(r, id=key) for r in rows if r["id"] == "a"])
        s = paired_report(rows, lock)["secondary"]
        self.assertEqual(s["decision"], "approved")
        for pair in s["pairs"].values():
            self.assertEqual(pair["p"], 1/10001)
            self.assertAlmostEqual(pair["holm_p"], 3/10001)
        for r in rows:
            if r["arm"] == "X":
                r["kl_sum"] = 0
        s = paired_report(rows, lock)["secondary"]
        self.assertEqual(s["pairs"]["D-X"]["decision"], "rejected")
        self.assertEqual(s["decision"], "rejected")

    def test_permutation_ties(self):
        rows, lock = fixture()
        rows = [r for r in rows if r["id"] not in lock["text"]]
        lock["text"] = {}
        for i, z in enumerate([-18, -54, 9, -36, -45, -9, -9, -27]):
            key = f"t{i}"
            lock["text"][key] = ("code", "math_en", "prose_en", "prose_es")[i//2]
            for arm, k in dict(BF16=0, D=18, A0=18, E=10, C=18-z, RND=18-z, X=18-z).items():
                rows.append(dict(id=key, arm=arm, kl_sum=k, count=127, candidate_nll_sum=127))
        secondary = paired_report(rows, lock)["secondary"]
        self.assertEqual(secondary["pairs"]["D-C"]["p"], 349/10001)
        self.assertEqual(secondary["decision"], "inconclusive")

    def test_exact_unbalanced_kl(self):
        rows, lock = fixture()
        lock["text"]["z"] = "prose_es"
        rows.extend([dict(r, id="z") for r in rows if r["id"] == "d"])
        for r in rows:
            if "kl_sum" in r and r["arm"] in ("E", "A0", "D"):
                values = (62, 62, 63) if r["arm"] == "E" else (63, 64, 64)
                r["kl_sum"] = dict(zip("dez", values)).get(r["id"], 1)
        p = paired_report(rows, lock)["primary"]
        self.assertEqual((p["point"], p["decision"]), (.98, "approved"))
