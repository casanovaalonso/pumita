"""Fixture checks for the dependency-free bank handoff."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
import qwen_h64_contract as c


class BankContract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root/"manifest.json"
        layers = {}
        for i in range(c.LAYERS):
            raw = bytes([i])*5
            (self.root/f"layer-{i:02}.bin").write_bytes(raw)
            layers[str(i)] = hashlib.sha256(raw).hexdigest()
        self.data = dict(format=c.FORMAT, table_sha256=c.TABLE_SHA256,
                         base_header_sha256=c.BASE_HEADER, layers=layers)
        self.manifest.write_text(json.dumps(self.data), encoding="utf-8")
        self.enterContext(patch.object(c, "BANK_BYTES", 5))

    def test_isolated_cli_needs_no_site_packages(self):
        result = subprocess.run([sys.executable, "-IBS", c.__file__, "--help"],
                                cwd=self.root, capture_output=True, check=True)
        self.assertIn(b"--manifest-sha256", result.stdout)

    def test_content_size_and_pin(self):
        receipt = c.verify_export(self.root, expected_manifest=c.digest(self.manifest))
        self.assertEqual(receipt["total_bytes"], 200)
        self.assertTrue(receipt["pinned"])
        with self.assertRaisesRegex(ValueError, "manifest SHA"):
            c.verify_export(self.root, expected_manifest="0"*64)
        with self.assertRaisesRegex(ValueError, "level table"):
            c.verify_export(self.root, table=self.manifest)
        bank = self.root/"layer-39.bin"
        for bad in (b"other", b""):
            bank.write_bytes(bad)
            with self.assertRaisesRegex(ValueError, "layer-39"):
                c.verify_export(self.root)

    def test_rejects_duplicate_and_invalid_layer_maps(self):
        raw = json.dumps(self.data).replace('"layers": {', '"layers": {"1":"bad", ')
        self.manifest.write_text(raw, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "duplicate JSON"):
            c.reference(self.root)
        for obj in (None, {**self.data, "layers": []}, {**self.data, "layers": {"0": True}}):
            self.manifest.write_text(json.dumps(obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                c.reference(self.root)
