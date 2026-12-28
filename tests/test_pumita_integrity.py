"""Adversarial CPU-only checks for export integrity and recovery."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

import numpy as np

from pumita.adapters.arrays import ArrayAdapter, example
from pumita.calibration import calibrate
from pumita.core import ModelSpec, QuantizationConfig
from pumita.pipeline import quantize, verify_export
from pumita.storage import canonical, fingerprint, read


class Encoder:
    table_sha256 = "a" * 64

    def __init__(self):
        self.calls = 0
        self.fail_at = None

    def encode(self, weights, gram, count, codec):
        self.calls += 1
        if self.calls == self.fail_at:
            raise OSError("interrupted")
        return (b"\x00\x3c" + bytes(16 if codec == "h64" else 32)) * (weights.size // 64)


class IntegrityTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.source = root / "source"
        example(self.source, ModelSpec(1, 2, 64, 64, 1))
        self.adapter = ArrayAdapter(self.source, self.source)
        self.stats = calibrate(self.adapter, root / "stats.json")
        self.encoder = Encoder()
        self.output = root / "output"

    def run_job(self):
        return quantize(
            self.adapter,
            self.stats,
            QuantizationConfig("uniform", 2.25),
            self.encoder,
            self.output,
            encoder_identity="cpu-test",
        )

    def test_truncated_matrix_rejected_by_verify_and_resume(self):
        self.run_job()
        matrix = self.output / "layers/0/0/gate.bin"
        matrix.write_bytes(matrix.read_bytes()[:-1])
        for operation in (lambda: verify_export(self.output), self.run_job):
            with self.assertRaisesRegex(ValueError, "Invalid matrix"):
                operation()

    def test_forged_receipt_identity_rejected(self):
        self.run_job()
        receipt = self.output / "layers/0/0/receipt.json"
        data = json.loads(receipt.read_text())
        data["fingerprint"] = "0" * 64
        receipt.write_text(json.dumps(data))
        for operation in (lambda: verify_export(self.output), self.run_job):
            with self.assertRaises(ValueError):
                operation()

    def test_bad_scale_refused_even_when_payload_hashes_agree(self):
        self.run_job()
        folder = self.output / "layers/0/0"
        matrix = folder / "gate.bin"
        raw = b"\x00\x7c" + matrix.read_bytes()[2:]
        matrix.write_bytes(raw)
        manifest = read(self.output / "manifest.json")
        expert = manifest["experts"][0]
        expert["matrices"]["gate"]["sha256"] = sha256(raw).hexdigest()
        (self.output / "manifest.json").write_bytes(canonical(manifest))
        (folder / "receipt.json").write_bytes(
            canonical(dict(expert=expert, fingerprint=manifest["fingerprint"]))
        )
        for operation in (lambda: verify_export(self.output), self.run_job):
            with self.assertRaisesRegex(ValueError, "FP16 scale"):
                operation()

    def test_plan_must_agree_with_calibration_and_configuration(self):
        self.run_job()
        run = read(self.output / "run.json")
        manifest = read(self.output / "manifest.json")
        run["precision"]["payload_bytes"] += 1
        manifest.update(precision=run["precision"], fingerprint=fingerprint(run))
        (self.output / "manifest.json").write_bytes(canonical(manifest))
        (self.output / "run.json").write_bytes(canonical(run))
        for path in self.output.glob("layers/*/*/receipt.json"):
            path.write_bytes(canonical(dict(read(path), fingerprint=manifest["fingerprint"])))
        with self.assertRaisesRegex(ValueError, "precision plan"):
            verify_export(self.output)

    def test_interruption_conflicting_unreceipted_payload_and_recovery(self):
        self.encoder.fail_at = 4
        with self.assertRaisesRegex(OSError, "interrupted"):
            self.run_job()
        self.assertFalse((self.output / "manifest.json").exists())
        self.assertTrue((self.output / "layers/0/0/receipt.json").exists())
        self.encoder.fail_at = None
        # Simulate a crash after a partial next expert's matrix was persisted.
        partial = self.output / "layers/0/1/gate.bin"
        partial.parent.mkdir(parents=True, exist_ok=True)
        partial.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "conflicting bytes"):
            self.run_job()
        self.assertFalse((self.output / "manifest.json").exists())
        partial.unlink()
        self.run_job()
        verify_export(self.output)

    def test_incompatible_weights_fail_before_receipt(self):
        weights = self.source / "layer-0/expert-0.npz"
        np.savez(
            weights, gate=np.zeros((1, 64), "f"), up=np.zeros((64, 64), "f"), down=np.zeros((64, 64), "f")
        )
        self.adapter = ArrayAdapter(self.source, self.source)
        self.stats = calibrate(self.adapter, self.source.parent / "new-stats.json")
        with self.assertRaisesRegex(ValueError, "Invalid gate weights"):
            self.run_job()
        self.assertFalse((self.output / "manifest.json").exists())
        self.assertFalse(list(self.output.rglob("receipt.json")))

    def test_json_rejects_nonfinite_values(self):
        path = self.source.parent / "receipt.json"
        for literal in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
            with self.subTest(literal=literal):
                path.write_text('{"nested": [{"value": ' + literal + "}]}")
                with self.assertRaises(ValueError):
                    read(path)


if __name__ == "__main__":
    unittest.main()
