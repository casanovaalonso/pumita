import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from tools.quant_amd.recipe import recipe_sha256, validate_recipe


ROOT = Path(__file__).resolve().parents[1]


def proposal():
    return json.loads((ROOT / "experiments/fisher/recipe.json").read_text("utf-8"))


class TestRecipe(unittest.TestCase):
    def test_missing_control(self):
        with self.assertRaises(ValueError):
            validate_recipe({"arms": ["E"]})
        recipe = proposal()
        recipe["method"]["arms"].remove("X")
        with self.assertRaises(ValueError):
            validate_recipe(recipe)

    def test_protocol(self):
        recipe = proposal()
        self.assertIsNone(validate_recipe(recipe))
        protocol = json.loads((ROOT / "docs/validacion-amd/protocolo-v0.json").read_text("utf-8"))
        for key in ("protocol_id", "scope", "local_reference", "method", "evaluation", "package"):
            self.assertEqual(recipe[key], protocol[key])
        self.assertEqual(recipe["pending"], dict.fromkeys(protocol["required_before_freeze"]))
        self.assertEqual(recipe["status"], "development")

    def test_missing_seed(self):
        for key in ("development_seeds", "confirmation_seed"):
            recipe = proposal()
            del recipe["method"][key]
            with self.assertRaises(ValueError):
                validate_recipe(recipe)

    def test_different_mask(self):
        recipe = proposal()
        recipe["algorithm"]["E"]["mask"] = "other"
        with self.assertRaises(ValueError):
            validate_recipe(recipe)

    def test_versioned_settings(self):
        for group, key, bad in [
            ("evaluation", "kl_direction", "candidate_to_BF16"),
            ("evaluation", "kl_ratio_point_max", 0.99),
            ("evaluation", "kl_ratio_ci_upper_exclusive", True),
            ("evaluation", "primary_pair", ["E", "C"]),
            ("method", "ranks", [8]),
            ("method", "same_bank", []),
            ("local_reference", "ffn_bytes", 0),
            ("local_reference", "control_sha256", "0" * 64),
            ("package", "repeat_processes", 1),
            ("selection", "configuration", ["rank"]),
            ("pending", "candidate_sha256", "0" * 64),
        ]:
            with self.subTest(key=key):
                recipe = proposal()
                self.assertIn(key, recipe[group])
                recipe[group][key] = bad
                with self.assertRaises(ValueError):
                    validate_recipe(recipe)

    def test_incomplete_freeze(self):
        for status in ("final", "frozen", "", None):
            recipe = proposal()
            recipe["status"] = status
            with self.assertRaises(ValueError):
                validate_recipe(recipe)
        recipe = proposal()
        del recipe["pending"]["method_commit"]
        with self.assertRaises(ValueError):
            validate_recipe(recipe)

    def test_constructor_and_json_drift_under_same_version(self):
        edited = proposal()
        edited["estimator"]["norm_floor"] = 1e-8
        with patch("tools.quant_amd.recipe.development_recipe", return_value=edited):
            with self.assertRaisesRegex(ValueError, "recipe_id"):
                validate_recipe(edited)

    def test_canonical_identity(self):
        recipe = proposal()
        encoded = json.dumps(recipe, ensure_ascii=False, sort_keys=True,
                             separators=(",", ":")).encode("utf-8")
        reverse = dict(reversed(list(recipe.items())))
        self.assertEqual(recipe_sha256(reverse), hashlib.sha256(encoded).hexdigest())
        recipe["evaluation"]["alpha"] = float("nan")
        with self.assertRaises(ValueError):
            validate_recipe(recipe)
