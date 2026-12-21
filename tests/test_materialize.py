"""M05 CLI tests use only the synthetic parent and simulated reader from test_overlays."""
import json
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from evaluation import materialize as cli
from evaluation import matrix as m
from evaluation.manifest import file_digest, write_once
if __package__:
    from . import test_overlays
else:
    import test_overlays


class Materialize(TestCase):
    def setUp(self):
        fixture = test_overlays.Overlay()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        self.parent = fixture.source
        self.fit = fixture.root / "fit"
        self.fit.mkdir()
        self.mask = fixture.root / "mask"
        self.mask.mkdir()
        self.out = fixture.root / "out"
        records = fixture.records
        arms = records[0]["arms"]
        audit = {}
        totals = dict(A0=dict(accepted=0, changed_weights=0, searches=0))
        for arm in m.METHOD["arms"][1:]:
            family = m.M01["algorithm"][arm]["bank"]
            selected = arm == "E"
            arms[arm] = dict(arms["E" if selected else "D"], family=family,
                             changed_weights=int(selected))
            audit[arm] = dict(winner=arms[arm]["indices"],
                              outputs=records[0]["families"][family]["outputs_hex"])
            totals[arm] = dict(accepted=160*int(selected), changed_weights=160*int(selected),
                               searches=960)
        write_once(self.mask/"units.json", fixture.mask)
        path = self.fit/"records.jsonl"
        path.write_bytes(b"".join(json.dumps(r).encode()+b"\n" for r in records))
        self.summary = dict(materializable=True, status="fit_only", scope="fit_selection_only", backend="cpu",
                            index_sha256="b"*64, view_sha256="d"*64,
                            sources={k+".py": "a"*64 for k in (
                                "qwen3_fisher_study", "pilot_capture", "pilot_weights", "ablation",
                                "candidates", "recipe", "study", "units", "curvature", "rerank", "resources")},
                            quality_measured=False, pins=records[0]["pins"], plan_sha256=cli.PLAN,
                            numerical_ranks=[32]*160, block_ranks=[
                                dict(predictive=[32]*3, activation=[32]*3)]*160,
                            deficient_units=[], no_signal_keep_q=[], records_sha256=file_digest(path),
                            audit_sha256=write_once(self.fit/"audit.json", [audit]*160),
                            arms=totals, physical_searches=3840)
        self.sha = write_once(self.fit/"summary.json", self.summary)
        p = self.summary["pins"]
        self.enterContext(patch("evaluation.development.catalog", return_value=dict(
            approved_view_sha256="d"*64, hashes=dict(fit=p["calibration_fit_sha256"], dev=p["dev_sha256"]))))

    def run_cell(self, arms=("D", "E")):
        return cli.run(fit=self.fit, summary_sha256=self.sha, mask=self.mask,
                       parent=self.parent, out=self.out, arms=arms)

    def test_roundtrip(self):
        inputs = cli.read_inputs(self.fit, self.sha, self.mask)
        self.assertEqual(inputs.pins.winners["E"][0], (1, 0, 0))
        self.assertEqual(inputs.pins.outputs["D"][2], None)
        products = self.run_cell()
        self.assertEqual(set(products), {"D", "E"})
        result = json.loads((self.out/"manifest.json").read_bytes())
        self.assertEqual(result["summary_sha256"], self.sha)
        self.assertGreater(result["peak_working_set_bytes"], 0)
        self.assertFalse(result["quality_measured"])
        for arm in ("D", "E"):
            row = result["products"][arm]
            self.assertEqual(row["sha256"], file_digest(self.out/f"{arm}.gguf"))
            self.assertGreater(row["wall_seconds"], 0)
        with self.assertRaises(FileExistsError):
            self.run_cell()

    def test_cli_selected_only(self):
        cli.main(["--fit", str(self.fit), "--summary-sha256", self.sha, "--mask", str(self.mask),
                  "--parent", str(self.parent), "--out", str(self.out), "--arms", "E"])
        self.assertEqual({p.name for p in self.out.iterdir()}, {"manifest.json", "E.gguf"})

    def test_pins_before_decode(self):
        for path in (self.fit/"summary.json", self.fit/"audit.json", self.fit/"records.jsonl",
                     self.mask/"units.json"):
            data = path.read_bytes()
            path.write_bytes(b"not-json")
            with self.subTest(path=path.name), self.assertRaisesRegex(ValueError, "SHA-256"):
                self.run_cell()
            path.write_bytes(data)
        self.assertFalse(self.out.exists())

    def test_omitted_or_incomplete(self):
        for key, value in (("materializable", False), ("status", "omitted_rank"), ("backend", "other"),
                           ("plan_sha256", "0"*64), ("numerical_ranks", [32]*159),
                           ("physical_searches", 1), ("block_ranks", [dict(
                            predictive=[8]*3, activation=[32]*3)]*160)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.repin({key: value})
                self.run_cell()
        self.assertFalse(self.out.exists())

    def test_reject_inconsistent_provenance(self):
        for update in (dict(index_sha256=None), dict(sources={}), dict(view_sha256="0"*64),
                       dict(view_sha256="c"*64), dict(block_ranks=[
                           dict(predictive=[32]*3, activation=[12, 15, 20])]*160)):
            self.repin(update)
            with self.assertRaises(ValueError):
                cli.read_inputs(self.fit, self.sha, self.mask)

    def test_tamper_before_final_manifest(self):
        publish = cli.overlays.materialize

        def race(*args, **kwargs):
            product = publish(*args, **kwargs)
            if product.arm == "E":
                with (self.out/"D.gguf").open("r+b") as stream:
                    stream.write(b"altered")
            return product

        with patch.object(cli.overlays, "materialize", race), self.assertRaises(ValueError):
            self.run_cell()
        self.assertFalse((self.out/"manifest.json").exists())

    def repin(self, updates):
        path = self.fit/"summary.json"
        path.write_bytes(json.dumps(dict(self.summary, **updates)).encode())
        self.sha = file_digest(path)

    def test_missing_last_unit(self):
        path = self.fit/"records.jsonl"
        path.write_bytes(b"\n".join(path.read_bytes().splitlines()[:-1])+b"\n")
        self.repin(dict(records_sha256=file_digest(path)))
        with self.assertRaises(ValueError):
            self.run_cell()
        self.assertFalse(self.out.exists())

    def test_audit_winner_substitution(self):
        path = self.fit/"audit.json"
        rows = json.loads(path.read_bytes())
        rows[-1]["E"]["winner"] = [0, 0, 0]
        path.write_bytes(json.dumps(rows).encode())
        self.repin(dict(audit_sha256=file_digest(path)))
        with self.assertRaises(ValueError):
            self.run_cell()
        self.assertFalse(self.out.exists())

    def test_disk_and_arm_safety(self):
        for args in (["D", "D"], ["../model"], ["A0"], []):
            with self.assertRaises(ValueError):
                self.run_cell(args)
        with patch.object(cli.shutil, "disk_usage", return_value=SimpleNamespace(
                free=m.REF["control_bytes"])), self.assertRaises(OSError):
            self.run_cell()
        self.assertFalse(self.out.exists())
