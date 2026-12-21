"""V05 design simulations on artificial pairs only."""
import math
import unittest

from evaluation.power import historical_example, simulate


DOMAINS = ("code", "math_en", "prose_en", "prose_es")


def kl_example():
    return {d: {d+"1": (98, 100), d+"2": (98, 100)} for d in DOMAINS}


class PowerTests(unittest.TestCase):
    def test_constant_differences_despite_rounding(self):
        pairs = {d: {d+str(i): (i+1, i) for i in range(30)} for d in DOMAINS}
        result = simulate("kl", pairs, dict.fromkeys(pairs, 30), trials=1, bootstrap=10)
        for d in DOMAINS:
            self.assertEqual(result["strata"][d]["paired_sd"], 0.)
            self.assertIn(f"{d}: no_observed_variation_in_difference", result["warnings"])

    def test_analytic_zero_signal(self):
        x = historical_example()
        self.assertEqual(x["discordance"], 25/256)
        self.assertEqual(x["detection_n"], {"2pp": 1915, "1pp": 7657})
        self.assertAlmostEqual(x["noninferiority_probability"], .825, delta=.002)
        self.assertEqual(x["true_difference_pp"], 0)

    def test_kl_equal_weight_point_and_ci(self):
        pairs = kl_example()
        sizes = dict.fromkeys(pairs, 3)
        sizes["code"] = 20
        x = simulate("kl", pairs, sizes, trials=6)
        self.assertEqual((x["passed"], x["probability"]), (6, 1))
        self.assertLess(x["mc95"][0], 1)
        self.assertEqual(x["bootstrap"], 10000)
        self.assertTrue(x["warnings"])
        pairs["code"] = {"x": (105, 100)}
        for d in DOMAINS[1:]:
            pairs[d] = {d: (95, 100)}
        self.assertEqual(simulate("kl", pairs, sizes, trials=4)["passed"], 4)
        pairs["code"] = {"x": (111, 100)}
        self.assertEqual(simulate("kl", pairs, sizes, trials=4)["passed"], 0)

    def test_kl_bootstrap_and_diagnostics(self):
        pairs = kl_example()
        pairs["code"] = {"a": (50, 100), "b": (145, 100)}
        sizes = dict.fromkeys(pairs, 2)
        a = simulate("kl", pairs, sizes, trials=100, seed=18, bootstrap=200)
        b = simulate("kl", {d: dict(reversed(list(pairs[d].items()))) for d in reversed(pairs)},
                     sizes, trials=100, seed=18, bootstrap=200)
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["strata"]["code"]["paired_sd"], 95/(127*math.sqrt(2)))
        self.assertLess(a["passed"], a["point_passed"])
        self.assertTrue(0 < a["passed"] < 100)
        self.assertFalse(a["v0_bootstrap"])

    def test_exact_raw_kl_boundary(self):
        sizes = dict.fromkeys(DOMAINS, 3)
        for scale in (1, 2**14):
            sums = {d: {d: (2107/scale, 2150/scale)} for d in DOMAINS}
            a, b = sums["code"]["code"]
            self.assertGreater((a/127)/(b/127), .98)
            report = simulate("kl", sums, sizes, trials=5)
            self.assertEqual((report["point_passed"], report["passed"]), (5, 5))
            self.assertEqual(report["kl_positions"], 127)
            self.assertEqual(report["strata"]["code"]["paired_mean"], (a-b)/127)

    def test_exact_conditional_benchmark(self):
        # Two independent fair draws. The 2.5% bootstrap quantile passes
        # only for two wins. Verify the simulated probability against 1/4.
        data = {"gsm8k": {"a": (True, False), "b": (False, True)}}
        out = simulate("gsm8k", data, {"gsm8k": 2}, trials=1000, bootstrap=200)
        self.assertAlmostEqual(out["probability"], .25, delta=.055)
        self.assertEqual(out["probability_bounds"], [out["probability"]]*2)
        self.assertTrue(out["mc95"][0] < out["probability"] < out["mc95"][1])
        self.assertIn("gsm8k: sparse_discordances", out["warnings"])

    def test_preserve_pairs_and_question_weights(self):
        pairs = {"a": {"q": (False, True)}, "b": {"r": (True, True)}}
        x = simulate("mmlu", pairs, {"a": 2, "b": 98}, trials=4)
        self.assertEqual(x["passed"], 4)
        self.assertEqual(x["margin_pp"], -2)
        self.assertEqual(simulate("mmlu", pairs, {"a": 3, "b": 97}, trials=4)["passed"], 0)
        same = {"gsm8k": {"q": (False, False), "r": (True, True)}}
        g = simulate("gsm8k", same, {"gsm8k": 100}, trials=5)
        self.assertEqual((g["passed"], g["margin_pp"]), (5, -3))
        self.assertEqual(g["strata"]["gsm8k"]["discordant"], 0)
        self.assertTrue(g["warnings"])

    def test_invalid_denominators_and_inputs(self):
        pairs = kl_example()
        sizes = dict.fromkeys(pairs, 3)
        zeros = {d: {d: (1, 0)} for d in pairs}
        x = simulate("kl", zeros, sizes, trials=3)
        self.assertEqual(x["undefined"], 3)
        self.assertEqual(x["probability_bounds"], [0, 1])
        self.assertIsNone(x["probability"])
        for kind, data, n in (("bad", pairs, sizes), ("kl", pairs, {}),
                              ("kl", {"x": {}}, {"x": 1}),
                              ("gsm8k", {"x": {"q": (True, True)}}, {"x": 5}),
                              ("mmlu", {"a": {"q": (0, 1)}}, {"a": 4}),
                              ("kl", dict(pairs, code={"x": (float("nan"), 1)}), sizes),
                              ("kl", dict(pairs, code={"math_en1": (2, 1)}), sizes)):
            with self.assertRaises(ValueError):
                simulate(kind, data, n, trials=3)
        for kwargs in (dict(trials=0), dict(trials=1, seed=True), dict(trials=1, bootstrap=1)):
            with self.assertRaises(ValueError):
                simulate("kl", pairs, sizes, **kwargs)
