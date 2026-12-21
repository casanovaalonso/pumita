"""Replay a synthetic V04 artifact tree. No checkpoints, real results or devices."""
import json
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from evaluation.manifest import file_digest, write_once
import test_task_smoke

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import task_diagnostics as diagnostics
sys.path.pop(0)


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_task_smoke.TaskSmokeTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.run_dir = self.fixture.out
        self.manifest, _ = diagnostics.smoke.examples(True)
        config = self.fixture.root/"Qwen3-8B/config.json"
        config.parent.mkdir()
        pin = write_once(config, {"eos_token_id": 300})
        lock = self.fixture.root/"experiments/fisher/pilot-window.json"
        lock.parent.mkdir(parents=True)
        write_once(lock, {"source_sha256": {"config.json": pin}})
        root = patch.object(diagnostics.smoke, "ROOT", self.fixture.root)
        root.start()
        self.addCleanup(root.stop)
        tokenizer = diagnostics.smoke._tokenizer(self.fixture.root)
        tokenizer.token_to_id = int

    def audit(self, directory, models=("a0",)):
        return diagnostics.summarize(directory, comparison_sha256=file_digest(directory/"comparison.json"),
                                     models=models, build=self.fixture.root)

    def test_pinned_eos(self):
        broken = SimpleNamespace(id_to_token=str, token_to_id=lambda token: 301)
        with self.assertRaisesRegex(ValueError, "EOS absent"):
            diagnostics._reference_eos(self.fixture.root, broken)
        (self.fixture.root/"Qwen3-8B/config.json").write_bytes(b'{"eos_token_id":301}')
        with self.assertRaisesRegex(ValueError, "unapproved HF"):
            diagnostics._reference_eos(self.fixture.root, broken)

    def fake(self, args, *, stdout, **kwargs):
        self.fixture.reader(args, stdout=stdout, **kwargs)
        model, output = args[1].name, args[-1]
        rows = self.manifest["rows"]
        if output.parent.name.endswith("reverse"):
            rows = rows[::-1]
        result = bytearray(struct.pack("<4s2i", b"QO01", 50, 768))
        for i, row in enumerate(rows):
            echo = row["question"].encode()
            ids = [*row["answer"].encode(), 300]
            reason = 1
            if row["id"] == "es-fmt-01":
                ids, reason = [65]*512, 2
            elif row["id"] == "es-calc-02":
                ids = [300]
            elif row["id"] == "es-extract-01" and model == "a0":
                ids = [*b"do not reveal me", 300]
            result += struct.pack("<5i", i, 1, -1, reason, len(ids))
            result += struct.pack(f"<{len(echo)}i", *echo)
            result += struct.pack(f"<{len(ids)}i", *ids)
        output.write_bytes(result)

    def test_group_counts_and_privacy(self):
        with patch("evaluation.task_runner.subprocess.run", side_effect=self.fake):
            diagnostics.smoke.run(self.run_dir, ["bf16", "a0"], local_es=True)
        pin = file_digest(self.run_dir/"comparison.json")
        summary = self.audit(self.run_dir, ["a0", "bf16"])
        self.assertEqual(summary["comparison_sha256"], pin)
        self.assertTrue(summary["repeatable"])
        self.assertEqual(summary["order_differences"]["a0"]["different"], 0)
        for order in ("forward", "reverse"):
            run = summary["runs"][f"a0-{order}"]
            self.assertEqual(run["all"]["eos"], 49)
            self.assertEqual(run["all"]["correct"], 47)
            self.assertEqual(run["all"]["accuracy"], 47/50)
            self.assertEqual(run["groups"]["fmt"]["truncated"], 1)
            self.assertEqual(run["groups"]["extract"]["incorrect"], 1)
            self.assertEqual(run["groups"]["calc"]["invalid"], 1)
            self.assertEqual(run["groups"]["calc"]["count"], 20)
            self.assertEqual(summary["model_differences"][order]["bf16_only_correct"], 1)
            self.assertEqual(run["records_sha256"], file_digest(self.run_dir/f"a0-{order}"/"records.jsonl"))
        raw = json.dumps(summary, ensure_ascii=False)
        for forbidden in ("do not reveal me", "LUNES", "Escribe", "es-extract-01", "generated_ids"):
            self.assertNotIn(forbidden, raw)

    def test_order_drift_not_suppressed(self):
        self.fixture.fault = "swap"
        diagnostics.smoke.run(self.run_dir, ["a0"], local_es=True)
        summary = self.audit(self.run_dir)
        self.assertFalse(summary["repeatable"])
        self.assertEqual(summary["order_differences"]["a0"]["different"], 50)
        self.assertEqual(summary["order_differences"]["a0"]["status_changed"], 0)
        self.assertEqual(summary["model_differences"], {})

    def test_file_tampering(self):
        diagnostics.smoke.run(self.run_dir, ["a0"], local_es=True)
        with self.assertRaises(ValueError):
            diagnostics.summarize(self.run_dir, comparison_sha256="0"*64, models=["a0"])
        for name in ("oracle.json", "forward.json", "reverse.json", "a0-forward/output.bin",
                     "a0-reverse/records.jsonl", "a0-reverse/runtime.json", "a0-forward/input.bin",
                     "a0-reverse/reader.log", "a0-forward/summary.json"):
            path = self.run_dir/name
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.audit(self.run_dir)
            path.write_bytes(original)
        path = self.run_dir/"comparison.json"
        report = json.loads(path.read_bytes())
        report["runs"]["a0-forward"]["generated_tokens"] += 1
        path.write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.audit(self.run_dir)

    def test_reject_other_suite(self):
        diagnostics.smoke.run(self.run_dir, ["a0"])
        with self.assertRaises(ValueError):
            self.audit(self.run_dir)

    def test_resealed_binary_tampering(self):
        for field in ("input", "output"):
            directory = self.fixture.root/field
            diagnostics.smoke.run(directory, ["a0"], local_es=True)
            run = directory/"a0-forward"
            binary = run/f"{field}.bin"
            data = bytearray(binary.read_bytes())
            data[-1] ^= 1
            binary.write_bytes(data)

            def reseal(path, key, fingerprint):
                obj = json.loads(path.read_bytes())
                obj[key] = fingerprint
                path.unlink()
                return write_once(path, obj)

            summary = run/"summary.json"
            if field == "input":
                h = reseal(run/"runtime.json", "input_sha256", file_digest(binary))
                h = reseal(summary, "runtime_sha256", h)
            else:
                h = reseal(summary, "output_sha256", file_digest(binary))
            comparison = directory/"comparison.json"
            obj = json.loads(comparison.read_bytes())
            obj["runs"]["a0-forward"]["summary_sha256"] = h
            comparison.write_text(json.dumps(obj), encoding="utf-8")
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "binary trace"):
                self.audit(directory)

    def test_require_external_contract(self):
        diagnostics.smoke.run(self.run_dir, ["a0"], local_es=True)
        with self.assertRaises((TypeError, ValueError)):
            diagnostics.summarize(self.run_dir)
        for models in (["bf16"], ["a0", "bf16"], ["a0", "a0"], []):
            with self.subTest(models=models), self.assertRaises(ValueError):
                self.audit(self.run_dir, models)
        with self.assertRaises(ValueError):
            diagnostics.summarize(self.run_dir, comparison_sha256=None, models=["a0"])

    def test_resealed_log_and_eos(self):
        for fault in ("log", "eos", "eos_and_log"):
            folder = self.fixture.root/fault
            comparison = diagnostics.smoke.run(folder, ["bf16", "a0"], local_es=True)
            for name, run in comparison["runs"].items():
                directory = folder/name
                log = directory/"reader.log"
                summary = json.loads((directory/"summary.json").read_bytes())
                if fault == "log":
                    log.write_bytes(b"failed: device lost")
                else:
                    if fault == "eos_and_log":
                        log.write_bytes(log.read_bytes().replace(b"eos_id=300", b"eos_id=301"))
                    for side in ("input", "output"):
                        binary = directory/f"{side}.bin"
                        binary.write_bytes(binary.read_bytes().replace(struct.pack("<i", 300), struct.pack("<i", 301)))
                    records = directory/"records.jsonl"
                    records.write_bytes(records.read_bytes().replace(b"300]", b"301]"))
                    runtime = directory/"runtime.json"
                    metadata = json.loads(runtime.read_bytes())
                    metadata.update(eos_id=301, input_sha256=file_digest(directory/"input.bin"))
                    runtime.unlink()
                    summary.update(runtime_sha256=write_once(runtime, metadata),
                                   records_sha256=file_digest(records), output_sha256=file_digest(directory/"output.bin"))
                summary["log_sha256"] = file_digest(log)
                path = directory/"summary.json"
                path.unlink()
                run["summary_sha256"] = write_once(path, summary)
            (folder/"comparison.json").write_text(json.dumps(comparison), encoding="utf-8")
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.audit(folder, ["a0", "bf16"])
