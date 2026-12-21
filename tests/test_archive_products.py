"""Recheck both generated D/E models against independent selection logs before archiving."""
import json
from unittest import TestCase

from evaluation import archive_products as archive
from evaluation import matrix as m
from evaluation.manifest import file_digest, write_once
from evaluation.product_delta import restore
if __package__:
    from . import test_materialize
else:
    import test_materialize


class Archive(TestCase):
    def setUp(self):
        c = test_materialize.Materialize()
        self.addCleanup(c.doCleanups)
        c.setUp()
        self.base = c.fit.parent
        c.summary.update(wall_seconds=3.0, peak_working_set_bytes=11)
        (c.fit/"summary.json").unlink()
        c.sha = write_once(c.fit/"summary.json", c.summary)
        c.run_cell()
        cost = self.base/"cost.json"
        pin = write_once(cost, dict(n=64, seed=11, index_sha256="b"*64, cached_shards=0,
                                    resumed=False, captured_shards=8, torch_max_memory_allocated_bytes=9,
                                    device_seconds=1.0, wall_seconds=2.0, peak_working_set_bytes=20,
                                    torch_max_memory_reserved_bytes=12))
        self.manifest = c.out/"manifest.json"
        self.kw = dict(fit=c.fit, mask=c.mask, products=c.out, parent=c.parent, out=self.base/"archive",
                       summary_sha256=c.sha, manifest_sha256=file_digest(self.manifest),
                       cost=cost, cost_sha256=pin)

    def test_roundtrip(self):
        out = self.kw["out"]
        pin = archive.run(**self.kw)
        self.assertEqual(file_digest(out/"archive.json"), pin)
        data = json.loads((out/"archive.json").read_bytes())
        self.assertEqual(data["shared_cost"]["peak_vram_bytes"], 12)
        for arm in "DE":
            full = self.kw["products"]/(arm+".gguf")
            row = data["products"][arm]
            self.assertEqual(row["searches"], 960)
            restore(self.kw["parent"], out/(arm+".delta"), out=self.base/arm,
                    parent_sha256=data["parent_sha256"], delta_sha256=row["delta_sha256"],
                    candidate_sha256=row["sha256"])
            self.assertEqual(full.read_bytes(), (self.base/arm).read_bytes())
        with self.assertRaises(FileExistsError):
            archive.run(**self.kw)

    def test_cli_verify_then_restore(self):
        from evaluation.product_delta import main
        pin = archive.run(**self.kw)
        target = self.base/"recovered.gguf"
        args = ["--archive", str(self.kw["out"]/"archive.json"), "--parent", str(self.kw["parent"]),
                "--arm", "E", "--archive-sha256", pin]
        with self.assertRaises(ValueError):
            main([*args[:-1], "0"*64, "--out", str(target)])
        main(args)
        self.assertFalse(target.exists())
        main([*args, "--out", str(target)])
        self.assertEqual(file_digest(target), file_digest(self.kw["products"]/"E.gguf"))
        with self.assertRaises(FileExistsError):
            main([*args, "--out", str(target)])

    def test_input_pins(self):
        for key in ["cost_sha256", "summary_sha256", "manifest_sha256"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                archive.run(**(self.kw | {key: "0"*64}))
        self.assertFalse(self.kw["out"].exists())

    def test_wrong_capture_even_if_repinned(self):
        path = self.kw["cost"]
        data = json.loads(path.read_bytes())
        data["seed"] = 29
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            archive.run(**(self.kw | dict(cost_sha256=file_digest(path))))

    def test_contradictory_capture(self):
        path = self.kw["cost"]
        data = json.loads(path.read_bytes())
        for changes in (dict(resumed=True), dict(cached_shards=False), dict(captured_shards=0),
                        dict(torch_max_memory_allocated_bytes=13), dict(n=64.0), dict(seed=11.0)):
            path.write_text(json.dumps(data | changes))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                archive.run(**(self.kw | dict(cost_sha256=file_digest(path))))
            self.assertFalse(self.kw["out"].exists())

    def resumed(self, *, first=None, last=None, wrong_prefix=False, wrong_run=False,
                wrong_runtime=False, incomplete=False, duplicate=False):
        """Two separate processes. The second directory contains a copy of the first two shards."""
        cost = self.kw["cost"]
        common = json.loads(cost.read_bytes())
        common["device"] = {"uuid": "test"}
        fit = self.kw["fit"]/"summary.json"
        summary = json.loads(fit.read_bytes())
        summary.update(torch="2.9", numpy="2.4")
        p = summary["pins"]
        report = dict(gguf=m.REF["bf16_sha256"], eligible_units_sha256=p["eligible_units_sha256"],
                      view_sha256=summary["view_sha256"],
                      **json.loads((self.kw["mask"]/"units.json").read_bytes())["calibration"])
        sources = {name+".py": "a"*64 for name in (
            "qwen3_transfer", "pilot_capture", "amd_q2", "qwen3_calibrate", "model",
            "finetune", "sensitivity", "batch_capture", "units")}
        run = dict(seed=11, mask_sha256=p["eligible_units_sha256"], teacher=m.REF["bf16_sha256"],
                   device=common["device"], fit_sha256=p["calibration_fit_sha256"],
                   m04_sha256=write_once(self.kw["mask"]/"run.json", report), sources=sources,
                   torch="other" if wrong_runtime else summary["torch"], numpy=summary["numpy"],
                   x="last_causal_token_H64")
        previous = self.base/"previous"
        previous.mkdir()
        shards = {}
        for i in range(8):
            name = f"fit-{i:03}.npz"
            shards[name] = write_once(self.base/name, 0 if duplicate else i)
        original = {k:v for k,v in list(shards.items())[:2]}
        if wrong_prefix:
            original["fit-000.npz"] = "1"*64
        prefix = dict(n=16, run_sha256=write_once(previous/"run.json", run), shards=original,
                      draws_sha256="7"*64, fit_sha256="5"*64)
        if incomplete:
            del prefix["draws_sha256"]
        prefix_pin = write_once(previous/"index-016.json", prefix)
        write_once(self.base/"index-016.json", prefix)
        if wrong_run:
            run["torch"] = "different"
        index = dict(n=64, run_sha256=write_once(self.base/"run.json", run), shards=shards,
                     draws_sha256=p["draws_sha256"], fit_sha256=p["fit_sha256"])
        summary["index_sha256"] = write_once(self.base/"index-064.json", index)
        fit.write_text(json.dumps(summary))
        manifest = json.loads(self.manifest.read_bytes())
        manifest["summary_sha256"] = file_digest(fit)
        manifest["peak_working_set_bytes"] = 13
        self.manifest.write_text(json.dumps(manifest))
        initial = dict(common, n=16, index_sha256=prefix_pin, captured_shards=2,
                       peak_working_set_bytes=25, torch_max_memory_reserved_bytes=14)
        earlier = previous/"cost.json"
        pin = write_once(earlier, initial | (first or {}))
        stage = dict(common, resumed=True, index_sha256=summary["index_sha256"],
                     cached_shards=2, captured_shards=6, wall_seconds=4.0)
        cost.write_text(json.dumps(stage | (last or {})))
        return dict(self.kw, previous_cost=[(earlier, pin)], cost_sha256=file_digest(cost),
                    summary_sha256=file_digest(fit), manifest_sha256=file_digest(self.manifest))

    def test_account_nested_capture_once_and_restore(self):
        from evaluation.product_delta import main
        kw = self.resumed()
        pin = archive.run(**kw)
        path = kw["out"]/"archive.json"
        report = json.loads(path.read_bytes())
        self.assertEqual(report["schema"], "m05-archive-v2")
        self.assertEqual(report["scope"], "shared_resumed_capture_fit_and_materialization_only")
        self.assertEqual([x["cost_sha256"] for x in report["capture_chain"]],
                         [kw["previous_cost"][0][1], kw["cost_sha256"]])
        self.assertEqual([x["n"] for x in report["capture_chain"]], [16, 64])
        self.assertEqual(report["shared_cost"], dict(
            gpu_hours=2/3600, peak_ram_bytes=25, peak_vram_bytes=14,
            wall_seconds=9.0+json.loads(self.manifest.read_bytes())["wall_seconds"]))
        target = self.base/"restore.gguf"
        main(["--archive", str(path), "--archive-sha256", pin, "--arm", "E",
              "--parent", str(kw["parent"]), "--out", str(target)])
        self.assertEqual(target.read_bytes(), (kw["products"]/"E.gguf").read_bytes())

    def test_require_complete_cost_chain(self):
        kw = self.resumed()
        path, pin = kw["previous_cost"][0]
        for entries in ([], [(path, "0"*64)], [(path, pin)]*2, [(kw["cost"], kw["cost_sha256"])]):
            with self.subTest(entries=entries), self.assertRaises(ValueError):
                archive.run(**dict(kw, previous_cost=entries))
        (self.base/"fit-000.npz").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            archive.run(**kw)
        self.assertFalse(kw["out"].exists())

    def test_changed_prefix_index(self):
        with self.assertRaises(ValueError):
            archive.run(**self.resumed(wrong_prefix=True))

    def test_changed_capture_context(self):
        with self.assertRaises(ValueError):
            archive.run(**self.resumed(wrong_run=True))

    def test_require_copied_prefix_index(self):
        kw = self.resumed()
        (self.base/"index-016.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            archive.run(**kw)

    def test_complete_prior_index(self):
        with self.assertRaises(ValueError):
            archive.run(**self.resumed(incomplete=True))

    def test_require_distinct_shards(self):
        with self.assertRaises(ValueError):
            archive.run(**self.resumed(duplicate=True))

    def test_capture_link_to_mask_report(self):
        kw = self.resumed()
        (self.kw["mask"]/"run.json").write_bytes(b"{}")
        with self.assertRaises(ValueError):
            archive.run(**kw)

    def test_capture_link_to_fit_runtime(self):
        with self.assertRaises(ValueError):
            archive.run(**self.resumed(wrong_runtime=True))

    def test_invalid_prior_charge_cannot_hide_behind_total(self):
        with self.assertRaises(ValueError):
            archive.run(**self.resumed(first=dict(device_seconds=3.0)))

    def test_stage_cost_device_must_match_run(self):
        with self.assertRaises(ValueError):
            archive.run(**self.resumed(last=dict(device={"uuid": "wrong"})))

    def test_missing_shards_in_second_charge(self):
        with self.assertRaises(ValueError):
            archive.run(**self.resumed(last=dict(cached_shards=3, captured_shards=5)))

    def test_inconsistent_sequential_timing(self):
        data = json.loads(self.manifest.read_bytes())
        data["wall_seconds"] = 1e-10
        self.manifest.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            archive.run(**(self.kw | dict(manifest_sha256=file_digest(self.manifest))))
        self.assertFalse(self.kw["out"].exists())

    def test_external_change_even_if_repinned(self):
        path = self.kw["products"]/"E.gguf"
        with path.open("r+b") as f:
            f.write(b"x")
        data = json.loads(self.manifest.read_bytes())
        data["products"]["E"]["sha256"] = file_digest(path)
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "outside mask"):
            archive.run(**(self.kw | dict(manifest_sha256=file_digest(self.manifest))))
        self.assertFalse(self.kw["out"].exists())
