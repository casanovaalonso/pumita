"""P04 smoke-test integration with synthetic files and a CPU-only reader double."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from evaluation import windows as w
from evaluation.manifest import file_digest
if __package__:
    from .test_eval_windows import synthetic, trace
else:
    from test_eval_windows import synthetic, trace

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
try:
    import base_smoke as smoke
finally:
    sys.path.pop(0)


class BaseSmokeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.build, self.package, self.out = root/"build", root/"product", root/"new"
        self.build.mkdir()
        self.package.mkdir()
        self.model = self.package/"model.gguf"
        self.report = self.package/"report.json"
        bf16 = self.build/"Qwen3-8B-BF16.gguf"
        exe = self.build/"reader"
        bf16.write_bytes(b"synthetic teacher")
        exe.write_bytes(b"stub")
        self.model.write_bytes(b"synthetic base")
        self.uuid = "ab"*16
        self.payload = dict(profile="qwen3-8b-base", encoder="h64-beam4-q4",
                            model_sha256=file_digest(self.model), input_sha256=file_digest(bf16),
                            bytes=self.model.stat().st_size, gpu_uuid=self.uuid,
                            table_sha256="ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f",
                            ggml_base_sha256="1"*64, h64_sha256="2"*64, beam_sha256="3"*64,
                            tensors={"trellis2": 102, "q4_0": 6, "q8_0": 146, "f32": 145})
        self.pin = self.write_report()
        self.reader = w.Reader({"bf16": bf16, "reader": exe},
                               {"bf16": file_digest(bf16), "reader": file_digest(exe)},
                               "Vulkan0", "pci:fake", 2, "f"*64,
                               {"adapter": {"vulkan": {"uuid": self.uuid}}})
        self.view = synthetic()
        self.calls = []
        self.fault = None
        refs = dict(bf16_sha256=file_digest(bf16), control_sha256="b"*64)
        self.enterContext(patch.object(smoke.base_package, "_reference", return_value=refs))
        self.enterContext(patch.object(w, "_load_view", return_value=self.view))
        self.open_reader = self.enterContext(patch.object(w, "_reader", return_value=self.reader))
        self.vocab = self.enterContext(patch.object(w, "_vocabulary", return_value=(2, "f"*64)))
        self.enterContext(patch.object(w.subprocess, "run", side_effect=self.generate))
        # A full clear/restore drops empty native variables on Windows.
        # The reader is mocked, so isolate only its Python environment.
        self.enterContext(patch.object(os, "environ", dict(os.environ, GGML_OP_OFFLOAD_MIN_BATCH="32")))

    def write_report(self, **kw):
        self.report.write_text(json.dumps(self.payload | kw), encoding="utf-8")
        return file_digest(self.report)

    def generate(self, args, *, stdout, **kwargs):
        exe, model, layers, device, identity, tokens, output, flag, count = args
        ngl = int(layers)
        self.assertEqual((exe, device, identity, flag, count),
                         (self.reader.files["reader"], "Vulkan0", "pci:fake", "--batch", "4"))
        self.assertEqual(model, self.reader.files["bf16"] if ngl == 34 else self.model)
        self.calls.append((ngl, int(os.environ["GGML_OP_OFFLOAD_MIN_BATCH"])))
        ids = np.fromfile(tokens, "<i4").reshape(4, 256)
        logits = np.zeros((4, 127, 2), "<f4")
        logits[:, :, 1] = {34: 0, 37: 1, 0: 1.25}[ngl]
        if self.fault == "nan" and ngl == 37:
            logits[0, 0, 1] = np.nan
        text = trace(ngl, 4, ids, logits)
        if ngl == 0:
            text = text.replace("backend=Vulkan0", "backend=CPU")
            if self.fault == "promoted":
                text = text.replace("backend=CPU", "backend=Vulkan0", 1)
            if self.fault == "process":
                raise TimeoutError("simulated failure")
        if self.fault == "digest" and ngl == 37:
            logits[2, 1, 0] += 1
        stdout.write(text.encode())
        logits.tofile(output)

    def run_smoke(self, **kw):
        return smoke.run(package=self.package, report_sha256=self.pin, view=self.build/"view",
                         out=self.out, build=self.build, **kw)

    def test_paired_and_host_matmuls(self):
        result = self.run_smoke()
        self.assertEqual(self.calls, [(34, 32), (37, 32), (0, 2147483647)])
        self.assertEqual(os.environ["GGML_OP_OFFLOAD_MIN_BATCH"], "32")
        self.open_reader.assert_called_once_with(self.build, "uuid:" + self.uuid, include_a0=False)
        self.assertEqual(set(result["pairs"]), {"bf16_to_base", "bf16_to_base_ngl0", "base_to_base_ngl0"})
        self.assertEqual(result["pairs"]["base_to_base_ngl0"]["max_logit_delta"], .25)
        self.assertEqual({pair["count"] for pair in result["pairs"].values()}, {508})
        runtime = json.loads((self.out/"runtime.json").read_bytes())
        self.assertNotIn("a0", runtime["input_hashes"])
        self.assertEqual(runtime["input_hashes"]["base"], self.payload["model_sha256"])
        self.assertEqual(runtime["input_hashes"]["report"], self.pin)
        self.assertEqual(result["runtime_sha256"], file_digest(self.out/"runtime.json"))
        self.assertEqual(result["study"]["ngl0_gpu_products"], [0]*4)
        self.assertFalse(result["study"]["cpu_without_vulkan"])
        self.assertEqual(result, json.loads((self.out/"scores.json").read_bytes()))
        records = json.loads((self.out/"0000"/"records.json").read_bytes())
        self.assertEqual([r["doc_id"] for r in records["bf16_to_base"]], ["d0", "d1", "d2", "d3"])
        for r in records["bf16_to_base"]:
            self.assertEqual(r["candidate_model_sha256"], self.payload["model_sha256"])
            self.assertEqual(r["teacher_model_sha256"], self.payload["input_sha256"])
        self.assertFalse(list(self.out.rglob("*.bin")))
        with self.assertRaises(FileExistsError):
            self.run_smoke()

    def test_vulkan_only(self):
        result = self.run_smoke(vulkan_only=True)
        self.assertEqual(self.calls, [(34, 32), (37, 32)])
        self.assertEqual(list(result["pairs"]), ["bf16_to_base"])
        self.assertIsNone(result["study"]["ngl0_gpu_products"])

    def test_package_guard_and_default_environment(self):
        os.environ.pop("GGML_OP_OFFLOAD_MIN_BATCH")
        with smoke._host_threshold():
            self.assertEqual(os.environ["GGML_OP_OFFLOAD_MIN_BATCH"], "2147483647")
        self.assertNotIn("GGML_OP_OFFLOAD_MIN_BATCH", os.environ)
        with smoke.base_package.open_package(self.package, self.pin) as (model, report):
            self.assertEqual(file_digest(model), report["model_sha256"])
            for path in (model, self.report):
                with self.assertRaises(PermissionError):
                    path.write_bytes(b"modified")
        self.model.write_bytes(b"released")
        self.report.write_bytes(b"released")

    def test_report_and_model_pins(self):
        self.pin = "0"*64
        with self.assertRaises(ValueError):
            self.run_smoke()
        self.report.write_text('{"profile":"other",' + json.dumps(self.payload)[1:], encoding="utf-8")
        self.pin = file_digest(self.report)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.run_smoke()
        for i, change in enumerate((dict(profile="a0"), dict(encoder="other"), dict(bytes=True),
                                    dict(bytes=10), dict(model_sha256="b"*64), dict(gpu_uuid="0"*32),
                                    dict(table_sha256="0"*64), dict(beam_sha256="bad"), dict(extra=1),
                                    dict(input_sha256="c"*64), dict(tensors={"trellis2": 102}))):
            self.out = self.out.parent/f"invalid{i}"
            self.pin = self.write_report(**change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.run_smoke()
        self.out = self.out.parent/"tampered"
        self.pin = self.write_report()
        self.model.write_bytes(b"X" * self.payload["bytes"])
        with self.assertRaises(ValueError):
            self.run_smoke()
        self.assertFalse(self.calls)
        self.open_reader.assert_not_called()

    def test_view_and_reader_identity(self):
        self.view["test"] = []
        with self.assertRaises(ValueError):
            self.run_smoke()
        del self.view["test"]
        self.out = self.out.parent/"mismatched"
        self.pin = self.write_report(gpu_uuid="cd"*16)
        with self.assertRaises(ValueError):
            self.run_smoke()
        self.out = self.out.parent/"vocab"
        self.pin = self.write_report()
        self.vocab.return_value = (2, "a"*64)
        with self.assertRaises(ValueError):
            self.run_smoke()
        self.assertFalse(self.calls)

    def test_bad_trace_or_logits_not_published(self):
        for self.fault in ("promoted", "digest", "nan", "process"):
            self.out = self.out.parent / self.fault
            with self.subTest(fault=self.fault), self.assertRaises(
                    TimeoutError if self.fault == "process" else ValueError):
                self.run_smoke()
            self.assertFalse((self.out/"scores.json").exists())
            self.assertFalse(list(self.out.rglob("*.bin")))
            self.assertEqual(os.environ["GGML_OP_OFFLOAD_MIN_BATCH"], "32")
            self.model.write_bytes(b"synthetic base")
