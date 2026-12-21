import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from evaluation import matrix as m
from evaluation.manifest import digest
from evaluation.matrix import AuditRun, Cost, build_matrix, check_pair


class Budget(TestCase):
    def setUp(self):
        # A tiny synthetic layout with all 108 matrices and all 160 disjoint units.
        self.data = bytearray(32)
        self.layout = {}
        for layer in range(36):
            for p in ("gate", "up", "down"):
                name = f"blk.{layer}.ffn_{p}.weight"
                fixed = name in m.REF["fixed_q4_0"]
                size = 2048 * (36 if fixed else 18)
                self.layout[name] = ("Q4_0" if fixed else "TRELLIS2", len(self.data), size)
                self.data.extend(bytes(size))
        self.data.extend(b"non-FFN")
        parent = bytes(self.data)
        sha = hashlib.sha256(parent).hexdigest()
        self.enterContext(patch.multiple(m, WIDTH=64, INTERMEDIATE=2048))
        self.enterContext(patch.dict(m.REF, control_bytes=len(parent), ffn_bytes=len(parent)-39,
                                     control_sha256=sha))
        self.enterContext(patch.object(m, "_open_parent", return_value=(parent, self.layout)))
        self.enterContext(patch.object(m, "_open_candidate", side_effect=lambda x: x))
        mask = dict(schema="m04-h64-v1", calibration=dict(fit_sha256="b"*64, traces_sha256="c"*64,
                                                        n=16, seed=11), units=[])
        for layer in (0, 1, 3, 18, 33):
            for i in range(32):
                b = dict(row=i, block=0)
                mask["units"].append(dict(layer=layer, gate=b, up=b, down=dict(row=0, block=i)))
        bank = bytearray(160*3*4*18)
        bank[20] = 9
        self.d = AuditRun("D", Path("parent"), sha, parent, self.layout.copy(), mask, digest(mask),
                          bytes(bank), 11, 64, 8, "b"*64, "d"*64, "e"*64, 1440, 0,
                          160*64, Cost(0.1, 400, 123, 456))
        self.data[34] = 9
        self.e = replace(self.d, arm="E", model=self.data, cost=Cost(0.12, 500, 789, 420))
        outputs = (bytes(2) + b"\x09" + bytes(51),) + (bytes(54),)*479
        original = ((0, 0, 0),)*160
        winners = dict.fromkeys(m.METHOD["arms"][1:], ((1, 0, 0), *original[1:]))
        winners.update(D=original, A=original)
        self.pins = m.AuditPins(11, 64, 8, "b"*64, "d"*64, "e"*64, "b"*64,
                                digest(mask), (32,)*160, dict.fromkeys(m.METHOD["arms"][1:], outputs),
                                winners)

    def audit(self, d, e):
        check_pair(d, e, pins=self.pins)

    def test_same_bytes_wrong_mask(self):
        d, e = self.d, self.e
        layout = e.layout.copy()
        a, b = "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"
        self.assertEqual(layout[a][2], layout[b][2])
        layout[a], layout[b] = layout[b], layout[a]
        e = replace(e, layout=layout)
        with self.assertRaises(ValueError):
            self.audit(d, e)

    def test_self_attestation_without_pins(self):
        with self.assertRaises(ValueError):
            check_pair(self.d, self.e)

    def test_permitted_bank_code_only(self):
        self.assertIsNone(self.audit(self.d, self.e))
        for i in (0, 32, 33, 34, 32 + 32*18 + 2, -1):
            data = self.data.copy()
            data[i] ^= 1
            with self.subTest(byte=i), self.assertRaises(ValueError):
                self.audit(self.d, replace(self.e, model=data))

    def test_swapped_products_and_unselected_codes(self):
        with self.assertRaises(ValueError):
            self.audit(replace(self.d, model=self.e.model), replace(self.e, model=self.d.model))
        with self.assertRaises(ValueError):
            self.audit(self.d, replace(self.e, model=self.d.model))

    def test_invalid_winner_record(self):
        chosen = self.pins.winners["E"]
        invalid = ((True, 0, 0), (1, 0), (4, 0, 0), (1, 2, 0), (0, 0, 0))
        cases = [None, chosen[:-1]] + [(first, *chosen[1:]) for first in invalid]
        for winner in cases:
            with self.subTest(first=winner and winner[0]), self.assertRaises(ValueError):
                pins = replace(self.pins, winners=dict(self.pins.winners, E=winner))
                check_pair(self.d, self.e, pins=pins)

    def test_impossible_cost(self):
        for cost in (Cost(0, 0, 0, 0), Cost(0, 1, 1, 1), Cost(1, 3599, 1, 1),
                     Cost(.1, 400, 0, 1), Cost(.1, 400, 1, 0)):
            with self.subTest(cost=cost), self.assertRaises(ValueError):
                self.audit(self.d, replace(self.e, cost=cost))

    def test_shared_fit_dev(self):
        value = self.d.dev_sha256
        with self.assertRaises(ValueError):
            check_pair(replace(self.d, fit_sha256=value), replace(self.e, fit_sha256=value),
                       pins=replace(self.pins, fit_sha256=value))

    def test_external_pins(self):
        for field in ("fit_sha256", "draws_sha256", "dev_sha256", "eligible_units_sha256"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.audit(replace(self.d, **{field: "1"*64}), replace(self.e, **{field: "1"*64}))
        for ranks in ((8,)*160, (65,)*160, (32,)*159, (True,)*160):
            with self.assertRaises(ValueError):
                check_pair(self.d, self.e, pins=replace(self.pins, numerical_ranks=ranks))
        with self.assertRaises(ValueError):
            check_pair(replace(self.d, dev_sha256="0"*64), replace(self.e, dev_sha256="0"*64),
                       pins=replace(self.pins, dev_sha256="0"*64))

    def test_fallback_requires_evidence(self):
        d, e = (replace(r, searches=1437, fallback_blocks=1) for r in (self.d, self.e))
        with self.assertRaises(ValueError):
            self.audit(d, e)
        outputs = self.pins.outputs["D"]
        pins = replace(self.pins, outputs=dict.fromkeys(("D", "E"), (*outputs[:-1], None)))
        check_pair(d, e, pins=pins)
        with self.assertRaises(ValueError):
            check_pair(d, e, pins=replace(pins, outputs=dict(
                D=pins.outputs["D"], E=(*outputs[:-2], None, outputs[-1]))))
        wrong = replace(pins, outputs=dict.fromkeys(("D", "E"), (None, *outputs[1:])))
        with self.assertRaises(ValueError):
            check_pair(d, e, pins=wrong)

    def test_matched_budget(self):
        for key, value in dict(seed=29, n=256, rank=16, parent_sha256="3"*64,
                               fit_sha256="4"*64, draws_sha256="5"*64, dev_sha256="6"*64,
                               searches=1441, tuples=10241, eligible_units_sha256="7"*64,
                               cost=Cost(float("nan"), 1, 1, 1)).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.audit(self.d, replace(self.e, **{key: value}))
        with self.assertRaises(ValueError):
            self.audit(replace(self.d, searches=1441), replace(self.e, searches=1441))

    def test_bank_identity(self):
        other = bytearray(self.d.bank)
        other[38] = 2
        for arm in ("E", "PERM"):
            with self.assertRaises(ValueError):
                self.audit(self.d, replace(self.e, bank=bytes(other), arm=arm))
        with self.assertRaises(ValueError):
            self.audit(self.d, replace(self.e, bank=bytes(other), arm="RND"))
        self.pins.outputs["RND"] = (bytes(other[18:72]), *self.pins.outputs["RND"][1:])
        self.audit(self.d, replace(self.e, bank=bytes(other), arm="RND"))
        other[36] = 9
        with self.assertRaises(ValueError):
            self.audit(self.d, replace(self.e, bank=bytes(other), arm="X"))

    def test_wrong_parent_and_common_corruption(self):
        self.data[0] = 2
        with self.assertRaises(ValueError):
            self.audit(replace(self.d, model=self.data), self.e)
        with patch.dict(m.REF, control_sha256="0"*64), self.assertRaises(ValueError):
            self.audit(self.d, self.e)

    def test_repeated_block(self):
        mask = self.d.mask
        mask["units"][1] = mask["units"][0]
        d = replace(self.d, eligible_units_sha256=digest(mask))
        with self.assertRaises(ValueError):
            check_pair(d, replace(d, arm="E"), pins=replace(self.pins, eligible_units_sha256=digest(mask)))

    def test_mask_provenance(self):
        for field, value in (("seed", 29), ("n", 64), ("seed", False), ("n", False),
                             ("fit_sha256", "a"*64), ("extra", 1)):
            with patch.dict(self.d.mask["calibration"], {field: value}):
                d = replace(self.d, eligible_units_sha256=digest(self.d.mask))
                with self.assertRaises(ValueError):
                    check_pair(d, replace(d, arm="E"),
                               pins=replace(self.pins, eligible_units_sha256=digest(d.mask)))

    def test_control_size(self):
        with self.assertRaises(ValueError):
            self.audit(self.d, replace(self.e, model=self.data[:-1]))
        with patch.dict(m.REF, ffn_bytes=m.REF["ffn_bytes"] + 1), self.assertRaises(ValueError):
            self.audit(self.d, self.e)

    def test_shared_direct_bank(self):
        other = bytearray(self.d.bank)
        other[38] = 2
        with self.assertRaises(ValueError):
            self.audit(replace(self.d, arm="A"), replace(self.e, bank=bytes(other), arm="C"))


class Plan(TestCase):
    def test_pilot_replacement(self):
        recipe = json.loads((m.FISHER / "dev-matrix.json").read_text())
        pilot = m.ROOT / "results/trellis-amd/qwen3-optimize-pilot.json"
        data = json.loads(pilot.read_text())
        read = Path.read_text
        for key in recipe["pilot_replays"]:
            for field, value in (("bytes", 1), ("sha256", "0"*64)):
                def tamper(path, *args, **kwargs):
                    return json.dumps(data) if path == pilot else read(path, *args, **kwargs)

                with (self.subTest(arm=key, field=field), patch.object(Path, "read_text", tamper),
                      patch.dict(data[key], {field: value}), self.assertRaises(ValueError)):
                    build_matrix(recipe)

    def test_dev_only(self):
        recipe = json.loads((Path(__file__).resolve().parents[1] /
                             "experiments/fisher/dev-matrix.json").read_text())
        runs = build_matrix(recipe)
        self.assertEqual(len([s for s in runs if s.arm == "E"]), 36)
        self.assertEqual(sum(s.status == "excluded_rank_ge_n" for s in runs), 48)
        self.assertEqual(sum(s.status == "pending_rank_and_P05" for s in runs), 240)
        masks = [s for s in runs if s.arm == "random_mask"]
        self.assertEqual([s.seed for s in masks], list(range(101, 111)))
        for s in masks:
            self.assertEqual(len(set(s.promoted)), 6)
            self.assertEqual([sum(p in item for item in s.promoted) for p in ("up","down","gate")],
                             [3, 2, 1])
        self.assertEqual(len([s for s in runs if s.arm == "capture"]), 4)
        self.assertEqual(sum(s.arm == "distill" for s in runs), 2)
        self.assertFalse(any(s.status == "executed" for s in runs))
        with self.assertRaises(ValueError):
            build_matrix(dict(recipe, split="test"))


class Contrasts(TestCase):
    def setUp(self):
        # Never inspect real pilot files in these tests.
        pilot = {arm: dict(sha256=digest(arm), bytes=123)
                 for arm in ("Joint", "SeqPilot", "JointPilot")}
        pilot["BF16"] = dict(sha256=m.REF["bf16_sha256"], bytes=16_388_043_808)
        pilot["FisherPilot"] = dict(sha256=m.REF["control_sha256"], bytes=m.REF["control_bytes"],
                                    parent="SeqPilot")
        self.enterContext(patch.object(m, "PILOT_SHA256", digest(pilot)))
        self.path = m.FISHER / "dev-matrix.json"
        read = Path.read_text

        def synthetic(path, *args, **kwargs):
            if path.name == "qwen3-optimize-pilot.json":
                return json.dumps(pilot)
            return read(path, *args, **kwargs)

        self.enterContext(patch.object(Path, "read_text", synthetic))

    def render(self, *args):
        import io
        from contextlib import redirect_stdout

        stream = io.StringIO()
        with redirect_stdout(stream):
            m.main(["--recipe", str(self.path), "--split", "dev", *args])
        return stream.getvalue()

    def test_registered_comparisons(self):
        raw = self.render()
        self.assertEqual(raw, self.render())
        plan = json.loads(raw)
        self.assertTrue(plan["plan_only"])
        self.assertEqual(len(plan["runs"]), 312)
        self.assertEqual(len(plan["run_ids"]), 312)
        runs = dict(zip(plan["run_ids"], plan["runs"], strict=True))
        self.assertEqual(len(runs), 312)
        rows = plan["contrasts"]
        self.assertEqual(len(rows), 388)
        self.assertEqual(plan["contrast_counts"], dict(pending=327, omitted=61))
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(set(runs), {key for row in rows for key in row["terms"]})
        for row in rows:
            self.assertEqual(sum(row["terms"].values()), 0)
            self.assertTrue(row["reason"])
            self.assertIn(row["status"], ("pending", "omitted"))
        for left, right in [("E", "D"), ("E", "A0"), ("D", "C"), ("D", "RND"),
                            ("D", "X"), ("B", "A"), ("C", "B"), ("E", "PERM"),
                            ("C", "A"), ("PERM", "D")]:
            pairs = [row for row in rows if row["factor"] == f"{left}-{right}"]
            self.assertEqual(len(pairs), 36)
            self.assertEqual(sum(row["status"] == "omitted" for row in pairs), 6)
            for row in pairs:
                a, b = [runs[k] for k in row["terms"]]
                self.assertEqual((a["arm"], b["arm"]), (left, right))
                if right != "A0":
                    self.assertEqual([(a[k], b[k]) for k in ("seed", "n", "rank")],
                                     [(a[k], a[k]) for k in ("seed", "n", "rank")])

    def test_promotion_lineage(self):
        import random
        plan = json.loads(self.render())
        runs = dict(zip(plan["run_ids"], plan["runs"], strict=True))
        seq = runs["SeqPilot"]["source_sha256"]
        for seed in range(101, 111):
            entry = runs[f"random_mask.{seed}"]
            self.assertEqual(entry["source_sha256"], seq)
            self.assertEqual(runs["FisherPilot"]["settings"]["parent_sha256"], seq)
            self.assertEqual(entry["settings"]["teacher_sha256"], m.REF["bf16_sha256"])
            rng = random.Random(seed)
            expected = [f"blk.{layer}.ffn_{p}.weight" for p, count in
                        (("down", 2), ("gate", 1), ("up", 3)) for layer in rng.sample(range(36), count)]
            self.assertEqual(entry["promoted"], expected)

    def test_inconsistent_internal_specs(self):
        plan = build_matrix(json.loads(self.path.read_text()))
        runs = {m._run_id(r): r for r in plan}
        for key, change in (("D.seed11.n64.r8", dict(status="excluded_rank_ge_n")),
                            ("E.seed11.n16.r16", dict(status="pending_rank_and_P05")),
                            ("X.seed11.n64.r8", dict(seed=29)),
                            ("random_mask.101", dict(source_sha256=runs["Joint"].source_sha256))):
            with self.subTest(key=key), self.assertRaises(ValueError):
                m._contrasts({**runs, key: replace(runs[key], **change)})

    def test_controls_and_omissions(self):
        plan = json.loads(self.render())
        rows = plan["contrasts"]
        self.assertEqual(sum(r["factor"] == "bit_allocation" for r in rows), 10)
        self.assertEqual(sum(r["factor"] == "capture" for r in rows), 2)
        self.assertEqual(sum(r["factor"] == "search" for r in rows), 2)
        self.assertEqual(sum(r["factor"] == "distillation" for r in rows), 1)
        interaction, = [r for r in rows if r["factor"] == "interaction"]
        self.assertEqual(interaction["terms"], {
            "capture.student.exact_fixed_scale": 1, "capture.student.beam4": -1,
            "capture.BF16.exact_fixed_scale": -1, "capture.BF16.beam4": 1})
        for control in ("LookAtMyQuant", "Q4_K_M"):
            row, = [r for r in rows if control in r["terms"]]
            self.assertEqual(row["interpretation"], "descriptive")
            self.assertEqual(row["status"], "omitted" if control == "LookAtMyQuant" else "pending")

    def test_tsv_matches_json(self):
        import csv
        rows = json.loads(self.render())["contrasts"]
        table = list(csv.DictReader(self.render("--format", "tsv").splitlines(), delimiter="\t"))
        for source, displayed in zip(rows, table, strict=True):
            displayed["terms"] = json.loads(displayed["terms"])
            self.assertEqual(source, displayed)
