"""CPU-only checks of distinct integrity, load and regression claims."""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from pumita.cli import main
from pumita.runtime import local
from pumita.runtime import qwen_h64_smoke as protocol
from pumita.storage import canonical, read


class VerificationModes(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.enterContext(patch.dict(os.environ, {"PUMITA_HOME": str(self.root)}))

    def test_integrity_without_runtime_and_same_size_corruption(self):
        path = self.root / "official.basalt"
        path.write_bytes(b"pack")
        sha = sha256(b"pack").hexdigest()
        cfg = {"models": {"2.25": str(path)}, "active": "2.25"}
        (self.root / "config.json").write_bytes(canonical(cfg))
        with (
            patch.dict(local.PACKS, {"2.25": ("uniform", 4, sha, "revision")}),
            patch.object(local, "hip_root", side_effect=AssertionError("device touched")),
            patch.object(local, "smoke", side_effect=AssertionError("engine launched")),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
            contextlib.redirect_stderr(io.StringIO()) as stderr,
        ):
            self.assertEqual(main(["verify", "--mode", "integrity"]), 0)
            report = json.loads(stdout.getvalue())
            self.assertEqual(report["mode"], "integrity")
            self.assertEqual(report["sha256"], sha)
            self.assertFalse(report["regression"])
            self.assertFalse(report["loaded"])
            path.write_bytes(b"fake")
            self.assertEqual(main(["verify", "--mode", "integrity"]), 1)
            self.assertIn("Unverified", stderr.getvalue())

    def test_load_only_quits_at_ready_and_records_no_parity(self):
        program = "\n".join(
            [
                "import sys",
                "print('/ runtime 70253.21 9070 XT 10240 ranked pairs 10240 resident experts', file=sys.stderr)",
                "print('INFO quant=Trellis-H64-2.25 expert_slots=10240 spill_experts=0 spec=1')",
                "print('READY 1024 stop', flush=True)",
                "sys.exit(0 if sys.stdin.readline().strip() == 'QUIT' else 17)",
            ]
        )
        out = self.root / "loaded"
        with (
            patch.object(protocol, "cases", side_effect=AssertionError("test prompts requested")),
            contextlib.redirect_stdout(io.StringIO()) as stdout,
        ):
            protocol.smoke(
                [sys.executable, "-u", "-c", program],
                self.root,
                dict(os.environ, HIP_VISIBLE_DEVICES="0"),
                out,
                load_only=True,
            )
        result = read(out / "result.json")
        self.assertTrue(result["passed"])
        self.assertEqual(result["mode"], "load")
        self.assertEqual(result["requests"], [])
        self.assertNotIn("fixture_sha256", result)
        self.assertNotIn("parity", stdout.getvalue())
        self.assertGreater(result["startup_seconds"], 0)

    def test_raw_artifact_cannot_claim_engine_load(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(main(["verify", str(self.root), "--mode", "load"]), 1)
            self.assertIn("integrity", err.getvalue())
