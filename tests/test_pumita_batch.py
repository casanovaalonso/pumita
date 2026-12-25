"""Batched projection ordering, shared factors, and model-independent policy costs."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pumita.adapters import reader
from pumita.adapters.arrays import ArrayAdapter, example
from pumita.calibration import calibrate
from pumita.core import ModelSpec, QuantizationConfig
from pumita.pipeline import quantize, verify_export
from pumita.policies import plan_precision
from pumita.quantizers import HipQuantizer


class Encoder:
    """Store some row-dependent bytes to detect transposition and role swaps."""

    table_sha256 = "0" * 64

    def __init__(self):
        self.shapes = []

    def encode(self, w, gram, count, codec):
        self_test = w.reshape(-1, 64)
        blocks = np.zeros((len(self_test), 18 if codec == "h64" else 34), "u1")
        blocks[:, 1] = 60
        blocks[:, 2:] = self_test[:, : blocks.shape[1] - 2].astype("f").view("u1")[:, ::4]
        return blocks.tobytes()

    def encode_h64_batch(self, w, grams, counts):
        self.shapes.append(w.shape)
        return np.stack(
            [
                np.frombuffer(self.encode(a, b, n, "h64"), dtype="u1")
                for a, b, n in zip(w, grams, counts, strict=True)
            ]
        )


class BatchTests(unittest.TestCase):
    def test_adapter_selection_rejects_ambiguous_directory(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("config.json", "params.json"):
                (root / name).touch()
            with self.assertRaises(ValueError):
                reader(root)

    def test_two_projections_and_costs(self):
        for experts in (1, 7, 16, 512):
            spec = ModelSpec(1, experts, 128, 64, 1, ("up", "down"))
            counts = [list(range(experts))]
            for bpw in (2.25, 2.5, 2.75, 3.25, 3.8, 4.25):
                plan = plan_precision(spec, counts, QuantizationConfig("mixed-expert", bpw))
                self.assertEqual(plan.weight_count, experts * 2 * 128 * 64)
                self.assertLessEqual(abs(plan.payload_bpw - bpw), 0.5 / experts + 1e-12)
                self.assertEqual(plan.q4_matrices, plan.down_quota + plan.full_quota)
                self.assertTrue(all(len(plan.codecs(k)) == 2 for k in spec.keys()))
                explicit = QuantizationConfig("explicit", bpw, plan.as_dict()["decisions"])
                self.assertEqual(plan_precision(spec, counts, explicit).decisions, plan.decisions)

    def compare(self, encoder):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            source = root / "input"
            example(source, ModelSpec(1, 7, 128, 64, 2))
            adapter = ArrayAdapter(source, source)
            stats = calibrate(adapter, root / "stats.json")
            config = QuantizationConfig("mixed-expert", 2.75)
            for n in (1, 3):
                out = root / str(n)
                manifest = quantize(
                    adapter, stats, config, encoder, out, encoder_identity="test", batch_size=n
                )
                self.assertEqual(len(verify_export(out)["experts"]), 7)
                if n == 1:
                    serial = manifest.experts
                else:
                    self.assertEqual(serial, manifest.experts)
                    # Resume with a partial group including a singleton.
                    (out / "layers/0/1/receipt.json").unlink()
                    resumed = quantize(
                        adapter, stats, config, encoder, out, encoder_identity="test", batch_size=n
                    )
                    self.assertEqual(manifest, resumed)

    def test_routing_order_after_grouping(self):
        encoder = Encoder()
        self.compare(encoder)
        self.assertIn((3, 128, 128), encoder.shapes)

    @unittest.skipUnless(os.environ.get("PUMITA_TEST_ENCODER_DIR"), "Set the HIP test environment")
    def test_real_batched_encoder(self):
        with HipQuantizer(
            Path(os.environ["PUMITA_TEST_ENCODER_DIR"]), Path(os.environ["PUMITA_TEST_TABLE"])
        ) as encoder:
            self.compare(encoder)
