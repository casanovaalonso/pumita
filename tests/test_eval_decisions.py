"""V05 sequential rules. All inputs are hand-built design examples."""
import itertools
import json
import unittest

import numpy as np

from evaluation.decisions import decide


def ci(point, lower, upper):
    return dict(point=point, lower=lower, upper=upper)


def passing():
    return dict(
        primary=ci(.98, .93, .999), product=ci(.98, .95, .99),
        sizes={"E": 10, "A0": 10},
        ppl=ci(1., .99, 1.01),
        domain_ppl={d: ci(1.03, .97, 1.06) for d in ("prose_en", "prose_es", "math_en", "code")},
        accuracy_pp={"mmlu": ci(0, -2, 1), "gsm8k": ci(0, -3, 5)},
        secondary={key: dict(difference=-.1, p=100/10001) for key in ("D-C", "D-RND", "D-X")},
        transfer="supported", perm="not_reproduced",
    )


class DecisionTests(unittest.TestCase):
    def test_inclusive_and_exclusive_bounds(self):
        x = passing()
        r = decide(**x)
        self.assertFalse(r["confirmatory"])
        self.assertIsNone(r["stopped_at"])
        self.assertEqual(r["sequence"], "approved")
        x["primary"]["upper"] = 1
        r = decide(**x)
        self.assertEqual(r["sequence"], "inconclusive")
        self.assertEqual(r["stopped_at"], "primary")
        self.assertTrue(r["product"]["exploratory"])
        self.assertTrue(r["secondary"]["exploratory"])
        self.assertEqual(r["secondary"]["decision"], "approved")
        x["primary"] = ci(1.02, 1.01, 1.04)
        self.assertEqual(decide(**x)["sequence"], "rejected")

    def test_noninferiority_and_deterministic_failure(self):
        for task, margin in (("mmlu", -2), ("gsm8k", -3)):
            x = passing()
            x["accuracy_pp"][task] = ci(margin-.1, margin-1, margin)
            r = decide(**x)
            self.assertEqual(r["sequence"], "inconclusive")
            self.assertEqual(r["stopped_at"], "product")
            self.assertTrue(r["secondary"]["exploratory"])
            x["accuracy_pp"][task]["upper"] -= .05
            self.assertEqual(decide(**x)["sequence"], "rejected")
        x = passing()
        x["ppl"]["upper"] = 1.011
        self.assertEqual(decide(**x)["sequence"], "inconclusive")
        x["sizes"]["E"] -= 1
        r = decide(**x)
        self.assertEqual(r["sequence"], "rejected")
        self.assertEqual(r["product"]["criteria"]["same_bytes"], "rejected")
        x["primary"]["upper"] = 1
        r = decide(**x)
        self.assertEqual(r["sequence"], "inconclusive")
        self.assertEqual(r["product"]["decision"], "rejected")

    def test_domain_and_product(self):
        x = passing()
        x["domain_ppl"]["code"] = ci(1.04, 1.03, 1.05)
        self.assertEqual(decide(**x)["sequence"], "inconclusive")
        x["domain_ppl"]["code"]["lower"] = 1.031
        self.assertEqual(decide(**x)["sequence"], "rejected")
        x = passing()
        x["product"] = ci(.99, .98, .995)
        self.assertEqual(decide(**x)["sequence"], "inconclusive")

    def test_three_directions_and_holm(self):
        x = passing()
        for pair in x["secondary"].values():
            pair["p"] = 170/10001
        self.assertEqual(decide(**x)["sequence"], "inconclusive")
        x["secondary"]["D-C"]["p"] = 100/10001
        self.assertEqual(decide(**x)["sequence"], "approved")
        x["secondary"]["D-X"]["difference"] = .1
        r = decide(**x)
        self.assertEqual(r["stopped_at"], "secondary")
        self.assertEqual(r["sequence"], "rejected")
        x["secondary"]["D-X"] = dict(difference=0., p=1.)
        self.assertEqual(decide(**x)["sequence"], "inconclusive")

    def test_diagnostics_do_not_create_new_significance_tests(self):
        for transfer, perm in itertools.product(
                ("supported", "inconclusive", "reversed"),
                ("not_reproduced", "inconclusive", "reproduced")):
            with self.subTest(transfer=transfer, perm=perm):
                r = decide(**dict(passing(), transfer=transfer, perm=perm))
                self.assertEqual(r["secondary"]["decision"], "approved")
                self.assertEqual(r["sequence"], "approved")
                self.assertIsNone(r["stopped_at"])
                self.assertEqual(r["diagnostics"], {
                    "transfer": dict(source="M03", kind="descriptive", value=transfer),
                    "perm": dict(source="PERM_development", kind="descriptive", value=perm)})
                json.dumps(r, allow_nan=False)

    def test_inputs_fail_closed_even_after_stop(self):
        for mutation in (
                lambda x: x["secondary"].pop("D-C"),
                lambda x: x["secondary"]["D-C"].update(p=0),
                lambda x: x["secondary"]["D-C"].update(p=.5),
                lambda x: x["secondary"]["D-C"].update(difference=float("nan")),
                lambda x: x["secondary"]["D-C"].update(holm_p=.001),
                lambda x: x["accuracy_pp"].pop("gsm8k"),
                lambda x: x["domain_ppl"].pop("prose_es"),
                lambda x: x["accuracy_pp"]["mmlu"].update(upper=101),
                lambda x: x["sizes"].update(E=True),
                lambda x: x["ppl"].update(lower=0),
                lambda x: x["product"].update(lower=1.1),
                lambda x: x["primary"].update(point=True),
                lambda x: x["primary"].update(lower=float("inf")),
                lambda x: x.update(transfer=np.array(["supported"])),
                lambda x: x.update(perm=np.array(["not_reproduced"])),
                lambda x: x.update(transfer=None)):
            x = passing()
            x["primary"]["upper"] = 1
            mutation(x)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                decide(**x)
