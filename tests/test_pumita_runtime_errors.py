"""CPU subprocess checks for runtime failures, diagnostics and recovery."""

import contextlib
import io
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
from argparse import Namespace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from pumita.cli import main
from pumita.runtime import local
from pumita.runtime import qwen_h64_smoke as runtime


class RuntimeFailureTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = dict(os.environ, HIP_VISIBLE_DEVICES="0")

    def run_engine(self, program, output):
        return runtime.smoke([sys.executable, "-u", "-c", program], self.root, self.env, output)

    def test_eof_exposes_engine_stderr_and_exit_code(self):
        out = self.root / "failed"
        program = "import sys; sys.stderr.write('HIP out of memory: allocation failed\\n'); sys.exit(17)"
        with self.assertRaisesRegex(ValueError, "HIP out of memory: allocation failed") as caught:
            self.run_engine(program, out)
        self.assertIn("exit code: 17", str(caught.exception))
        report = json.loads((out / "result.json").read_text())
        self.assertFalse(report["passed"])
        self.assertEqual(report["exit"], 17)
        self.assertIn("HIP out of memory", report["error"])
        self.assertIn("HIP out of memory", (out / "server.err").read_text())

    def test_timeout_kills_child_and_reports_timeout(self):
        out = self.root / "timeout"
        timer = threading.Timer
        with patch.object(runtime, "Timer", side_effect=lambda _seconds, callback: timer(0.2, callback)):
            with self.assertRaisesRegex(ValueError, "timed out after 300 seconds"):
                self.run_engine("import time; time.sleep(20)", out)
        report = json.loads((out / "result.json").read_text())
        self.assertFalse(report["passed"])
        self.assertNotEqual(report["exit"], 0)
        self.assertIn("timed out", report["error"])

    def test_engine_protocol_error_and_stderr_are_preserved(self):
        out = self.root / "protocol"
        program = (
            "import sys; print('device initialization failed', file=sys.stderr, flush=True); "
            "print('ERR device', flush=True); sys.exit(5)"
        )
        with self.assertRaisesRegex(ValueError, "device initialization failed"):
            self.run_engine(program, out)
        self.assertIn("ERR device", (out / "server.out").read_text())
        self.assertNotEqual(json.loads((out / "result.json").read_text())["exit"], 0)

    def test_recovery_after_engine_failure(self):
        with self.assertRaises(ValueError):
            self.run_engine("import sys; sys.exit(2)", self.root / "first")
        case = dict(
            name="tiny", prompt=[1] * 128, length=2, sha256=sha256(struct.pack("<2i", 0, 42)).hexdigest()
        )
        program = "\n".join(
            [
                "import sys",
                "print('/ runtime 70253.21 9070 XT 10240 ranked pairs 10240 resident experts', file=sys.stderr, flush=True)",
                "print('INFO quant=Trellis-H64-2.25 expert_slots=10240 spill_experts=0 spec=1', flush=True)",
                "print('READY 1024 stop', flush=True)",
                "sys.stdin.readline()",
                "print('T 0\\nT 42\\nDONE 2 128 100 1 length 0 0 0 0 0 0 0 0.0 128 0 2', flush=True)",
                "sys.stdin.readline()",
            ]
        )
        with patch.object(runtime, "cases", return_value=[case]):
            self.assertEqual(self.run_engine(program, self.root / "second"), 0)
        report = json.loads((self.root / "second/result.json").read_text())
        self.assertTrue(report["passed"])
        row, = report["requests"]
        self.assertEqual(row["prefill_seconds"], 0.1)
        self.assertEqual(row["decode_seconds"], 0.001)
        self.assertGreaterEqual(row["first_token_seconds"], 0)
        self.assertLessEqual(row["first_token_seconds"], row["response_seconds"])

    def test_nonzero_exit_after_valid_reply_is_not_success(self):
        case = dict(
            name="tiny", prompt=[1] * 128, length=2, sha256=sha256(struct.pack("<2i", 0, 42)).hexdigest()
        )
        program = "\n".join(
            [
                "import sys",
                "print('INFO quant=Trellis-H64-2.25 expert_slots=10240 spill_experts=0 spec=1', flush=True)",
                "print('READY 1024 stop', flush=True)",
                "sys.stdin.readline()",
                "print('T 0\\nT 42\\nDONE 2 128 100 1 length 0 0 0 0 0 0 0 0.0 128 0 2', flush=True)",
                "sys.stdin.readline()",
                "print('shutdown failed', file=sys.stderr, flush=True)",
                "sys.exit(9)",
            ]
        )
        out = self.root / "bad-exit"
        with patch.object(runtime, "cases", return_value=[case]):
            with self.assertRaisesRegex(ValueError, "shutdown failed"):
                self.run_engine(program, out)
        report = json.loads((out / "result.json").read_text())
        self.assertFalse(report["passed"])
        self.assertEqual(report["exit"], 9)

    def test_invalid_configuration_reports_and_recovers(self):
        config = self.root / "config.json"
        with patch.dict(os.environ, {"PUMITA_HOME": str(self.root)}):
            for content in (
                "{",
                "[]",
                '{"models": []}',
                '{"models": {}, "sdk": 3}',
                '{"models": {}, "bad": 1e999}',
            ):
                with self.subTest(content=content):
                    config.write_text(content)
                    errors = io.StringIO()
                    with contextlib.redirect_stderr(errors):
                        self.assertEqual(main(["models"]), 1)
                    self.assertIn("Invalid configuration", errors.getvalue())
                    self.assertEqual(config.read_text(), content)
            config.write_text('{"models": {}}')
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(["models"]), 0)

    def test_missing_registered_pack_recovers_managed_copy_without_network(self):
        data = b"valid synthetic pack"
        checksum = sha256(data).hexdigest()
        target = self.root / "weights/Qwen4-35B-A3B-Pumita-2.75bpw.basalt"
        target.parent.mkdir()
        target.write_bytes(data)
        config = {"models": {"2.75": str(self.root / "missing.basalt")}, "active": "2.75"}
        args = Namespace(action="install", pack="2.75", file=None, sha256=None, caldera=None, device=None)
        with (
            patch.dict(os.environ, {"PUMITA_HOME": str(self.root)}),
            patch.dict(local.PACKS, {"2.75": ("d275", len(data), checksum, "revision")}),
            patch.object(local, "urlopen", side_effect=AssertionError("network prohibited")),
            patch.object(local, "download", side_effect=AssertionError("download prohibited")),
        ):
            self.assertEqual(local.install(args, config)["installed"], str(target.resolve()))
            self.assertEqual(local.read(self.root / "config.json")["models"]["2.75"], str(target.resolve()))
            self.assertEqual(target.read_bytes(), data)

    def test_invalid_managed_copy_is_never_overwritten_or_registered(self):
        data = b"valid synthetic pack"
        target = self.root / "weights/Qwen4-35B-A3B-Pumita-2.75bpw.basalt"
        target.parent.mkdir()
        args = Namespace(action="install", pack="2.75", file=None, sha256=None, caldera=None, device=None)
        with (
            patch.dict(os.environ, {"PUMITA_HOME": str(self.root)}),
            patch.dict(local.PACKS, {"2.75": ("d275", len(data), sha256(data).hexdigest(), "revision")}),
            patch.object(local, "download", side_effect=AssertionError("download prohibited")),
        ):
            for bad in (b"short", b"x" * len(data)):
                target.write_bytes(bad)
                config = {"models": {"2.75": str(self.root / "missing.basalt")}}
                with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "Wrong size or SHA-256"):
                    local.install(args, config)
                self.assertEqual(target.read_bytes(), bad)
                self.assertFalse((self.root / "config.json").exists())
            target.unlink()
            with self.assertRaisesRegex(FileNotFoundError, "managed copy is also missing"):
                local.install(args, config)

    def test_models_and_doctor_report_sizes_without_hashing(self):
        missing, wrong, valid = (self.root / p for p in ("missing", "wrong", "valid"))
        wrong.write_bytes(b"bad")
        valid.write_bytes(b"abcdef")
        config = {
            "models": {
                "2.25": str(missing),
                "2.75": str(wrong),
                "local": dict(file=str(valid), bytes=6, sha256="a" * 64, origin="local", pack="d275"),
            }
        }
        (self.root / "config.json").write_bytes(local.canonical(config))
        with (
            patch.dict(os.environ, {"PUMITA_HOME": str(self.root)}),
            patch.dict(
                local.PACKS,
                {"2.25": ("uniform", 6, "b" * 64, "revision"), "2.75": ("d275", 6, "c" * 64, "revision")},
            ),
            patch.object(local, "digest", side_effect=AssertionError("no content hashing")),
            patch.object(local, "hip_root", return_value=self.root / "sdk"),
            patch.object(local, "devices", return_value={0: {}}),
        ):
            listing = local.run(Namespace(action="models"))
            doctor = local.run(Namespace(action="doctor"))["models"]
        for name, state in (("2.25", "missing"), ("2.75", "wrong_size"), ("local", "present_unverified")):
            for result in (listing, doctor):
                self.assertEqual(result[name]["status"], state)
                self.assertIs(result[name]["hash_verified"], False)

    def test_bad_registration_field_types_are_reported(self):
        config = self.root / "config.json"
        for invalid in (
            {"models": {"2.75": []}},
            {"models": {}, "active": []},
            {"models": {}, "device": True},
            {"models": {}, "caldera": []},
            {"models": {}, "engine_sha256": []},
            {"models": {"local": []}},
        ):
            with self.subTest(invalid=invalid):
                config.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    local.load_config(config)


if __name__ == "__main__":
    unittest.main()
