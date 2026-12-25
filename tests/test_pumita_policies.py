"""CPU-only precision allocation and published-recipe parity checks."""

import json
import sys
import unittest
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pumita.core import ExpertSpec, ModelSpec, QuantizationConfig
from pumita.policies import PrecisionPlan, plan_precision


class PrecisionPolicyTests(unittest.TestCase):
    def setUp(self):
        self.spec = ModelSpec(layers=2, experts=8, width=128, mid=64, top_k=2)
        self.counts = [[1] * 8, list(range(8))]

    def plan(self, policy="mixed-expert", bpw=2.75, **kwargs):
        return plan_precision(self.spec, self.counts, QuantizationConfig(policy=policy, bpw=bpw, **kwargs))

    def test_published_qwen_configuration_has_exact_bytes_and_codecs(self):
        spec = ModelSpec(layers=40, experts=256, width=2048, mid=512, top_k=8)
        counts = [[1] * 256 for _ in range(40)]
        counts[0][255] = 2
        result = plan_precision(spec, counts, QuantizationConfig(policy="mixed-expert", bpw=2.75))
        self.assertIsInstance(result, PrecisionPlan)
        self.assertEqual((result.down_quota, result.full_quota), (128, 32))
        self.assertEqual(result.codecs(ExpertSpec(layer=0, expert=255)), ("q4",) * 3)
        self.assertEqual(result.codecs(ExpertSpec(layer=0, expert=30)), ("q4",) * 3)
        self.assertEqual(result.codecs(ExpertSpec(layer=0, expert=31)), ("h64", "h64", "q4"))
        self.assertEqual(result.codecs(ExpertSpec(layer=0, expert=127)), ("h64",) * 3)
        for layer in result.decisions:
            self.assertEqual(layer.count(("q4",) * 3), 32)
            self.assertEqual(layer.count(("h64", "h64", "q4")), 96)
            self.assertEqual(layer.count(("h64",) * 3), 128)
        self.assertEqual(result.payload_bytes, 11_072_962_560)
        self.assertEqual(result.header_bytes, 122_880)
        self.assertEqual(result.expert_bytes, 11_073_085_440)
        self.assertEqual(result.payload_bpw, 2.75)
        self.assertEqual(result.bpw, 2.75 + 2**-15)

    def test_uniform_is_h64_only(self):
        result = self.plan("uniform", 2.25)
        self.assertEqual(result.codecs(ExpertSpec(layer=0, expert=0)), ("h64",) * 3)
        self.assertEqual(result.header_bytes, 0)
        self.assertEqual(result.bpw, 2.25)
        for bpw in (2.5, 3.25, 4.25):
            with self.assertRaises(ValueError):
                self.plan("uniform", bpw)

    def test_generic_three_tier_ranking_and_stable_ties(self):
        result = self.plan()
        self.assertEqual((result.down_quota, result.full_quota), (4, 1))
        self.assertEqual(result.decisions[0][:4], (("q4",) * 3,) + (("h64", "h64", "q4"),) * 3)
        self.assertEqual(result.decisions[1][-1], ("q4",) * 3)
        self.assertEqual(result.decisions[1][:4], (("h64",) * 3,) * 4)
        self.assertEqual(result.payload_bpw, 2.75)
        self.assertEqual(result, self.plan())

    def test_down_only_and_equal_matrix_budget(self):
        down = self.plan("mixed-down", 2.75)
        mixed = self.plan("mixed-expert", 2.75)
        self.assertEqual((down.down_quota, down.full_quota), (6, 0))
        self.assertEqual(down.expert_bytes, mixed.expert_bytes)
        self.assertFalse(any(codecs[0] == "q4" for row in down.decisions for codecs in row))
        with self.assertRaises(ValueError):
            self.plan("mixed-down", 3.0)

    def test_arbitrary_budgets_are_nearest_representable_payloads(self):
        for experts in (1, 2, 3, 5, 17):
            spec = ModelSpec(layers=1, experts=experts, width=64, mid=192, top_k=1)
            feasible = {p + 2 * f for p in range(experts + 1) for f in range(p + 1)}
            for step in range(81):
                target = 2.25 + step / 40
                result = plan_precision(
                    spec, [[0] * experts], QuantizationConfig(policy="mixed-expert", bpw=target)
                )
                best = min(abs(2.25 + 2 * n / (3 * experts) - target) for n in feasible)
                self.assertAlmostEqual(abs(result.payload_bpw - target), best, places=12)
                self.assertEqual(result.expert_bytes, result.payload_bytes + result.header_bytes)
                self.assertEqual(result.header_bytes, result.q4_matrices * 16)

    def test_payload_midpoint_ties_choose_fewer_upgrades(self):
        # E=8: a matrix costs 1/12 bpw, so 2.375 is halfway between 1 and 2.
        result = self.plan("mixed-expert", 2.375)
        self.assertEqual(result.q4_matrices, self.spec.layers)
        # The unrepresentable next-to-last count also ties down to fewer upgrades.
        result = self.plan("mixed-expert", Fraction(25, 6))
        self.assertEqual(result.q4_matrices // self.spec.layers, 22)

    def test_explicit_covers_every_expert_and_preserves_projection_order(self):
        mapping = {f"{i}:{e}": ["h64"] * 3 for i in range(2) for e in range(8)}
        mapping["0:1"] = ["q4", "h64", "q4"]
        result = self.plan("explicit", explicit=mapping)
        mapping["0:1"][0] = "h64"
        self.assertEqual(result.codecs(ExpertSpec(layer=0, expert=1)), ("q4", "h64", "q4"))
        self.assertEqual(result.q4_matrices, 2)
        self.assertIsNone(result.full_quota)
        summary = result.as_dict()
        self.assertEqual(json.loads(json.dumps(summary, allow_nan=False)), summary)
        self.assertEqual(summary["decisions"]["0:1"], ["q4", "h64", "q4"])
        self.assertEqual(summary["expert_bytes"], summary["payload_bytes"] + summary["header_bytes"])

    def test_invalid_counts_and_configuration(self):
        for counts in (
            None,
            [],
            self.counts[:1],
            [[0] * 7] * 2,
            [[-1] * 8] * 2,
            [[True] * 8] * 2,
            [[1.0] * 8] * 2,
            [[float("nan")] * 8] * 2,
        ):
            with self.subTest(counts=counts), self.assertRaises(ValueError):
                plan_precision(self.spec, counts, QuantizationConfig())
        for bpw in (True, "2.75", 2.0, 4.5, float("nan"), float("inf")):
            with self.subTest(bpw=bpw), self.assertRaises(ValueError):
                self.plan(bpw=bpw)
        with self.assertRaises(ValueError):
            self.plan("unknown")
        with self.assertRaises(ValueError):
            self.plan("uniform", explicit={})

    def test_explicit_rejects_missing_extra_alias_and_invalid_codecs(self):
        valid = {f"{i}:{e}": ["h64"] * 3 for i in range(2) for e in range(8)}
        invalid = [None, {}, {**valid, "0:8": ["h64"] * 3}, {**valid, "00:1": ["h64"] * 3}]
        invalid.extend(
            {**valid, "0:1": bad} for bad in (["q4"], ["h64", "H64", "q4"], "h64", [1, "q4", "h64"])
        )
        for mapping in invalid:
            with self.subTest(mapping=mapping), self.assertRaises(ValueError):
                self.plan("explicit", explicit=mapping)

    def test_invalid_expert_lookup_rejects_negative_index(self):
        from types import SimpleNamespace

        result = self.plan()
        for layer, expert in ((-1, 0), (0, -1), (2, 0), (0, 8), (True, 0)):
            with self.assertRaises(ValueError):
                result.codecs(SimpleNamespace(layer=layer, expert=expert))


if __name__ == "__main__":
    unittest.main()
