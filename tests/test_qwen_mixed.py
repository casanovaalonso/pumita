import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_mixed as mix


def ranking():
    return dict(schema="qwen4-importance-v1", tokens=262144, fit_sha256=mix.FIT_SHA256,
                split="fit", top_k=8, provenance=dict(bank_manifest_sha256=mix.BANK_MANIFEST,
                                                     table_sha256=mix.TABLE_SHA256),
                revision=mix.REVISION, layers=[dict(layer=i, score=float(i)) for i in range(40)])


class MixedTest(unittest.TestCase):
    def test_exact_budget_and_layout(self):
        plan = mix.allocate(ranking(), 12232654848)
        self.assertEqual(plan["promoted"], list(range(26, 40)))
        self.assertEqual(plan["routed_bytes"], 12230590464)
        self.assertEqual(plan["bpw"], 3.0375)
        self.assertEqual(plan["unspent"], 2064384)
        lines = mix.layout(plan).decode().splitlines()
        self.assertEqual(len(lines), 42)
        self.assertIn("total 12230590464", lines[0])
        self.assertIn(mix.TABLE_SHA256, lines[1])
        pos = 0
        for i, line in enumerate(lines[2:]):
            t, size = (224, 884736) if i < 26 else (12, 1769472)
            self.assertEqual(list(map(int, line.split())), [i, t, t, pos, size, t])
            pos += 256 * size
        self.assertEqual(pos, plan["routed_bytes"])
        self.assertEqual(len(mix.allocate(ranking(), pos - 1)["promoted"]), 13)

    def test_invalid_inputs(self):
        for change in (dict(split="eval"), dict(top_k=1), dict(provenance={}),
                       dict(fit_sha256='wrong'), dict(tokens=256), dict(revision="wrong"),
                       dict(layers=ranking()["layers"][:-1])):
            with self.assertRaises(ValueError):
                mix.allocate(ranking() | change, 12232654848)
        for change in (dict(layer=1), dict(score=float("nan")), dict(score=-1), dict(layer=False)):
            data = ranking()
            data["layers"][0].update(change)
            with self.assertRaises(ValueError):
                mix.allocate(data, 12232654848)
        with self.assertRaises(ValueError):
            mix.allocate(ranking(), 9059696639)

    def test_random_control_and_ties(self):
        data = ranking()
        for row in data["layers"]:
            row["score"] = 1.0
        p = mix.allocate(data, 12232654848)
        self.assertEqual(p["promoted"], list(range(14)))
        r = mix.allocate(data, 12232654848, 20261224)
        self.assertEqual(r, mix.allocate(data, 12232654848, 20261224))
        self.assertNotEqual(p["promoted"], r["promoted"])
        self.assertEqual(r["routed_bytes"], p["routed_bytes"])

    def test_truncated_extra_and_wrong_size_chunks(self):
        self.assertEqual(list(mix.validate([b"ab", b"cd"], 2, 2)), [b"ab", b"cd"])
        for chunks in ([b"ab"], [b"ab"] * 3, [b"ab", b"c"]):
            with self.assertRaises(ValueError):
                list(mix.validate(chunks, 2, 2))

    def test_file_cap_includes_metadata_alignment(self):
        # Section starts are 16, 32, 64.
        self.assertEqual(mix.file_size([1, 21, 100], 8, 16), 164)
        with self.assertRaises(ValueError):
            mix.enforce(148, 147)
        mix.enforce(148, 148)

    def test_reserved_scratch_is_not_part_of_the_model_budget(self):
        self.assertEqual(mix.RESERVE_BYTES, 13 * 2**30)
        mix.enforce(28493369661 + mix.RESERVE_BYTES, 66375483392)
