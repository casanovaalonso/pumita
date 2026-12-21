"""Synthetic V03 theoretical product audit. No archived products or model required."""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

from evaluation import materialize, matrix as m, seed_report
from evaluation.manifest import file_digest, write_once
if __package__:
    from . import test_materialize
else:
    import test_materialize

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import pilot_products as oracle
sys.path.pop(0)


class PilotProducts(TestCase):
    def setUp(self):
        c = test_materialize.Materialize()
        self.addCleanup(c.doCleanups)
        c.setUp()
        # Adapt the existing synthetic fit to the N16/r8 development cell.
        records = c.fit / "records.jsonl"
        rows = [json.loads(line) for line in records.read_bytes().splitlines()]
        for row in rows:
            row["pins"]["n"] = 16
            row["numerical_rank"] = 12
        records.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
        c.summary["pins"]["n"] = 16
        c.repin(dict(numerical_ranks=[12]*160, records_sha256=file_digest(records),
                     block_ranks=[dict(predictive=[12]*3, activation=[12]*3)]*160))
        parent = c.parent.read_bytes()
        self.enterContext(patch.object(seed_report, "CONTROL_BYTES", len(parent)))
        self.enterContext(patch.object(seed_report.pilot, "A0", sha256(parent).hexdigest()))
        # Ground truth uses a dense, direct edit of the miniature model.
        candidate = bytearray(parent)
        layout = m._open_parent(c.parent)[1]
        for layer in (0, 1, 3, 18, 33):
            base = layout[f"blk.{layer}.ffn_gate.weight"][1]
            for i in range(32):
                candidate[base + 18*i + 17] = 8
        self.expected = {"D": sha256(parent).hexdigest(), "E": sha256(candidate).hexdigest()}
        self.archive = dict(schema="m05-archive-v1", seed=11, n=16, rank=8,
                            scope="shared_capture_fit_and_materialization_only", quality_measured=False,
                            manifest_sha256="7"*64, cost_sha256="9"*64, summary_sha256=c.sha,
                            mask_sha256=c.summary["pins"]["eligible_units_sha256"],
                            parent_sha256=self.expected["D"], products={
                                arm: dict(sha256=pin, bytes=len(parent), changed_bytes=(160 if arm=="E" else 0),
                                          searches=960, tuples=10240, delta_sha256="8"*64)
                                for arm, pin in self.expected.items()})
        path = c.fit.parent / "archive.json"
        self.kw = dict(fit=c.fit, summary_sha256=c.sha, mask=c.mask, parent=c.parent,
                       archive=path, archive_sha256=write_once(path, self.archive),
                       out=c.fit.parent / "oracle.json")

    def test_independent_hashes(self):
        args = [v for k, item in self.kw.items() for v in ("--"+k.replace("_", "-"), str(item))]
        with patch("evaluation.overlays._publish", side_effect=AssertionError), \
                patch("evaluation.product_delta.create", side_effect=AssertionError):
            oracle.main(args)
        result = json.loads(self.kw["out"].read_bytes())
        self.assertFalse(result["quality_measured"])
        self.assertFalse(result["materialized"])
        self.assertEqual(set(result["products"]), set(materialize.ARMS))
        for arm, product in result["products"].items():
            changed = 160 if arm == "E" else 0
            self.assertEqual(product["sha256"], self.expected.get(arm, self.expected["D"]))
            self.assertEqual(product["bytes"], m.REF["control_bytes"])
            self.assertEqual(product["searches"], 960)
            self.assertEqual(product["fallback_blocks"], 160)
            self.assertEqual(product["tuples"], 10240)
            for key in ("changed_triples", "changed_blocks", "changed_bytes"):
                self.assertEqual(product[key], changed)
            self.assertEqual(product["changed_bytes_by_triple"], [[int(arm == "E"), 0, 0]]*160)
        with self.assertRaises(FileExistsError):
            oracle.run(**self.kw)

    def test_wrong_external_pins_and_archive(self):
        for key in ("summary_sha256", "archive_sha256"):
            with self.assertRaises(ValueError):
                oracle.run(**{**self.kw, key: "f"*64})
        for row, key, value in [(self.archive, "mask_sha256", "f"*64),
                                (self.archive, "summary_sha256", "f"*64),
                                (self.archive, "seed", 29),
                                (self.archive["products"]["E"], "sha256", "e"*64),
                                (self.archive["products"]["E"], "changed_bytes", 159)]:
            with patch.dict(row, {key: value}), self.subTest(key=key):
                self.kw["archive"].write_text(json.dumps(self.archive), "utf-8")
                with self.assertRaises(ValueError):
                    oracle.run(**{**self.kw, "archive_sha256": file_digest(self.kw["archive"])})
        self.assertFalse(self.kw["out"].exists())

    def test_mutated_after_preflight(self):
        args = self.kw
        inputs = materialize.read_inputs(args["fit"], args["summary_sha256"], args["mask"])
        # Break evidence after read_inputs to exercise the independent oracle.
        logs = inputs.pins.outputs["E"]
        malformed = [replace(inputs.pins, winners=dict(inputs.pins.winners, E=((0, 0, 0),)*160)),
                     replace(inputs.pins, outputs=dict(inputs.pins.outputs, E=(None, *logs[1:])))]
        for pins in malformed:
            with patch.object(materialize, "read_inputs", return_value=replace(inputs, pins=pins)):
                with self.assertRaises(ValueError):
                    oracle.run(**args)
        with patch.object(materialize, "read_inputs", return_value=inputs):
            with patch.dict(inputs.records[0]["arms"]["E"], costs=[0.]*64):
                with self.assertRaises(ValueError):
                    oracle.run(**args)
            with patch.dict(inputs.records[0]["families"]["predictive"], codes_hex="00"*216):
                with self.assertRaises(ValueError):
                    oracle.run(**args)
            with patch.dict(inputs.mask["units"][1], inputs.mask["units"][0]):
                with self.assertRaisesRegex(ValueError, "repeated block"):
                    oracle.run(**args)
            with patch.dict(inputs.summary["arms"]["RND"], searches=1):
                with self.assertRaisesRegex(ValueError, "search count"):
                    oracle.run(**args)
            different_scale = (b"\x00\x40"+logs[0][2:], *logs[1:])
            with patch.dict(inputs.pins.outputs, A=different_scale):
                with self.assertRaisesRegex(ValueError, "scale"):
                    oracle.run(**args)
            # A real search returning three originals and an explicit fallback
            # produce the same bytes but are different logs in a shared family.
            with patch.dict(inputs.pins.outputs, D=(*logs[:2], logs[1], *logs[3:])), \
                    patch.dict(inputs.summary["arms"]["D"], searches=963):
                with self.assertRaisesRegex(ValueError, "different banks or searches"):
                    oracle.run(**args)
        self.assertFalse(args["out"].exists())

    def test_parent_outside_mask(self):
        with self.kw["parent"].open("r+b") as f:
            f.write(b"!")
        with self.assertRaises(ValueError):
            oracle.run(**self.kw)
        self.assertFalse(self.kw["out"].exists())
