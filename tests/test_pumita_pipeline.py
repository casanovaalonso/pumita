"""Check real receipts with a CPU test double. No production CPU encoder fallback."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pumita.adapters.arrays import ArrayAdapter, example
from pumita.calibration import calibrate, load_stats, moments
from pumita.core import ExpertSpec, ModelSpec, QuantizationConfig
from pumita.pipeline import quantize, verify_export
from pumita.policies import plan_precision
from pumita.quantizers import matrix_bytes


class Encoder:
    table_sha256 = "a" * 64

    def __init__(self):
        self.calls = 0

    def encode(self, w, gram, count, codec):
        self.calls += 1
        if not count:
            np.testing.assert_array_equal(gram, np.eye(w.shape[1]))
        if self.calls == 5:
            raise OSError("simulated interruption")
        return (b"\x00\x3c" + bytes(16 if codec == "h64" else 32)) * (w.size // 64)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.source = root / "example input"
        example(self.source)
        self.adapter = ArrayAdapter(self.source, self.source)
        self.out = root / "out"
        self.config = QuantizationConfig("mixed-expert", 2.75)
        self.stats = calibrate(self.adapter, root / "stats.json")
        self.assertEqual(self.stats, load_stats(root / "stats.json"))
        self.encoder = Encoder()

    def encode(self, identity="fake-1"):
        return quantize(
            self.adapter, self.stats, self.config, self.encoder, self.out, encoder_identity=identity
        )

    def test_interruption_resume_and_verify(self):
        with self.assertRaisesRegex(OSError, "interruption"):
            self.encode()
        self.assertFalse((self.out / "manifest.json").exists())
        with self.assertRaisesRegex(ValueError, "different job"):
            self.encode("fake-2")
        self.encoder.table_sha256 = "b" * 64
        with self.assertRaisesRegex(ValueError, "different job"):
            self.encode()
        self.encoder.table_sha256 = "a" * 64
        manifest = self.encode()
        self.assertEqual(self.encoder.calls, 26)
        self.assertEqual(manifest, self.encode())
        self.assertEqual(self.encoder.calls, 26)
        data = verify_export(self.out)
        self.assertEqual(len(data["experts"]), 8)
        self.assertEqual(
            sum(f.stat().st_size for f in self.out.rglob("*.bin")), data["precision"]["payload_bytes"]
        )
        # Changing a byte in a completed bank must fail both paths.
        path = self.out / "layers/0/0/up.bin"
        path.write_bytes(bytes(path.stat().st_size))
        for operation in (self.encode, lambda: verify_export(self.out)):
            with self.assertRaisesRegex(ValueError, "Invalid matrix"):
                operation()

    def test_wrong_routes_and_cached_input(self):
        self.adapter.counts(0)
        np.savez(
            self.source / "routes-0.npz",
            ids=np.zeros((10, 2), dtype="i"),
            inputs=np.zeros((10, 256), dtype="f"),
        )
        for operation in (lambda: self.adapter.counts(0), self.encode):
            with self.assertRaisesRegex(ValueError, "Changed data"):
                operation()
        with self.assertRaisesRegex(ValueError, "Invalid routes"):
            ArrayAdapter(self.source, self.source).counts(0)

    def test_invalid_activation_count_and_bad_weights(self):
        self.stats.counts[0] = [64, 64, 0, 0]
        with self.assertRaisesRegex(ValueError, "Calibration changed"):
            self.encode()
        self.assertFalse((self.out / "manifest.json").exists())

    def test_geometry_and_empty_expert(self):
        for dims in (
            (2, 4, 256, 128, 2),
            (4, 16, 1024, 256, 4),
            (3, 32, 4096, 1024, 6),
            (40, 256, 2048, 512, 8),
        ):
            spec = ModelSpec(*dims)
            counts = [[1] * spec.experts for _ in range(spec.layers)]
            plan = plan_precision(spec, counts, self.config)
            self.assertEqual(
                sum(
                    matrix_bytes(*spec.shape(role), codec)
                    for key in spec.keys()
                    for role, codec in zip(("gate", "up", "down"), plan.codecs(key))
                ),
                plan.payload_bytes,
            )
        for dims in ((1, 4, 65, 128, 2), (1, 4, 128, 64, 5), (1, 4, 128, 0, 1)):
            with self.assertRaises(ValueError):
                ModelSpec(*dims)
        gate, up, _ = self.adapter.weights(ExpertSpec(0, 0))
        g, h = moments(np.empty((0, 256), "f"), gate, up)
        np.testing.assert_array_equal(g, np.eye(256))
        np.testing.assert_array_equal(h, np.eye(128))

    def test_zero_payload_is_not_published(self):
        def zeros(w, gram, count, codec):
            return bytes(matrix_bytes(*w.shape, codec))

        self.encoder.encode = zeros
        with self.assertRaisesRegex(ValueError, "FP16 scale"):
            self.encode()
        self.assertFalse((self.out / "manifest.json").exists())
        self.assertFalse(list(self.out.rglob("receipt.json")))

    def test_manifest_tamper(self):
        self.encoder.calls = 6
        self.encode()
        path = self.out / "manifest.json"
        data = json.loads(path.read_bytes())
        data["precision"]["expert_bytes"] += 1
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            verify_export(self.out)
