"""CPU contract of the Windows base converter. No weights or GPU required."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class BaseProfile(unittest.TestCase):
    def test_pilot_mask_is_explicit(self):
        root = Path(__file__).resolve().parents[1]
        ref = json.loads((root / "docs/validacion-amd/protocolo-v0.json").read_bytes())["local_reference"]
        profile = json.loads((root / "profiles/qwen3-8b-base.json").read_bytes())
        self.assertEqual(profile["profile"], "qwen3-8b-base")
        self.assertEqual(profile["source_sha256"], ref["bf16_sha256"])
        self.assertEqual(profile["encoder"], "h64-beam4-q4")
        self.assertCountEqual(profile["fixed_q4_0"], ref["fixed_q4_0"])
        self.assertEqual(profile["trellis2_count"], 102)
        self.assertEqual(profile["ffn_bytes"], ref["ffn_bytes"])
        self.assertEqual(profile["calibration_at_conversion"], False)
        self.assertEqual(profile["mask_origin"], "FisherPilot")


class RoundTrip(unittest.TestCase):
    def setUp(self):
        if not os.environ.get("QWEN_CONVERTER"):
            self.skipTest("QWEN_CONVERTER not configured")
        self.cli = Path(os.environ["QWEN_CONVERTER"]).resolve(strict=True)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "source ñ 漢字.gguf"
        self.source.write_bytes(b"GGUF" + bytes(40))
        self.output = self.root / "output á"
        self.args = ["convert", "--profile", "qwen3-8b-base",
                     "--input", self.source, "--out", self.output]

    def invoke(self, cli, *args):
        return subprocess.run([cli, *args], cwd=self.root, capture_output=True, timeout=30)

    def test_interrupted_export(self):
        # The native harness raises after the header, each tensor and report,
        # then checks the uncommitted directory after hard process termination.
        result = self.invoke(self.cli.with_name("gguf_staging.exe"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.source.read_bytes(), b"GGUF" + bytes(40))

    def test_truncation_and_destination(self):
        result = self.invoke(self.cli, *self.args)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn(b"BF16", result.stderr)
        self.assertFalse(self.output.exists())
        self.output.mkdir()
        control = self.output / "model.gguf"
        control.write_bytes(b"protected")
        result = self.invoke(self.cli, *self.args)
        self.assertEqual(result.returncode, 1)
        self.assertIn(b"already exists", result.stderr)
        self.assertEqual(control.read_bytes(), b"protected")
        self.assertEqual(self.source.read_bytes(), b"GGUF" + bytes(40))
        self.assertFalse(list(self.root.glob(".quant-partial-*")))

    def test_reject_ambiguous_request(self):
        for args in (self.args[:-2], self.args + ["--out", self.source],
                     self.args + ["--gpu", "bad"], self.args + ["--force"],
                     [*self.args[:2], "qwen3-8b-fisher-e", *self.args[3:]]):
            with self.subTest(args=args):
                result = self.invoke(self.cli, *args)
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertFalse(self.output.exists())
                self.assertEqual(self.source.read_bytes(), b"GGUF" + bytes(40))
