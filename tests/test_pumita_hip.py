"""Numerical smoke, one complete routed expert per geometry, including unwitnessed routes."""

import os
import unittest
from pathlib import Path

import numpy as np

from pumita.calibration import moments
from pumita.core import ModelSpec
from pumita.quantizers import HipQuantizer, decode_matrix
from pumita.quantizers._reference import pack_q4_reference


@unittest.skipUnless(
    os.getenv("PUMITA_TEST_ENCODER_DIR") and os.getenv("PUMITA_TEST_TABLE"),
    "requires the local HIP 7.2.1 encoders and table",
)
class GeometrySmoke(unittest.TestCase):
    def test_nano_native_dimensions(self):
        """One synthetic MXFP4 expert with both real (including 768-wide) orientations."""
        from pumita.adapters.mistral5_nano import (
            SPEC,
            Mistral5NanoAdapter,
            dequantize_mxfp4,
        )

        rng = np.random.default_rng(9071)
        x = rng.standard_normal((32, SPEC.width), dtype="f")
        weights = []
        for role in SPEC.roles:
            rows, cols = SPEC.shape(role)
            packed = rng.integers(0, 256, (rows, cols // 2), dtype="u1")
            scales = rng.integers(119, 122, (rows, cols // 32), dtype="u1")
            weights.append(dequantize_mxfp4(packed, scales))
        # Pure activation path, independent of the file reader and routing.
        adapter = object.__new__(Mistral5NanoAdapter)
        grams = adapter.moments(x, tuple(weights))
        table = Path(os.environ["PUMITA_TEST_TABLE"])
        with HipQuantizer(Path(os.environ["PUMITA_TEST_ENCODER_DIR"]), table) as enc:
            for w, gram in zip(weights, grams, strict=True):
                raw = enc.encode(w, gram, len(x), "h64")
                self.assertEqual(len(raw), 884736)
                decoded = decode_matrix(raw, *w.shape, "h64", table)
                self.assertTrue(np.isfinite(decoded).all())
                self.assertLess(np.linalg.norm(decoded - w), np.linalg.norm(w))
                self.assertEqual(enc.encode(w, gram, len(x), "q4"), pack_q4_reference(w).tobytes())

    def test_swiglu_and_projections(self):
        table = Path(os.environ["PUMITA_TEST_TABLE"])
        for dims in (
            (2, 4, 256, 128, 2),
            (4, 16, 1024, 256, 4),
            (3, 32, 4096, 1024, 6),
            (40, 256, 2048, 512, 8),
        ):
            spec = ModelSpec(*dims)
            rng = np.random.default_rng(9070)
            x = rng.standard_normal((32, spec.width), dtype="f")
            gate, up, down = [
                rng.normal(0, 0.03, spec.shape(role)).astype("f") for role in ("gate", "up", "down")
            ]
            g, h = moments(x, gate, up)
            with (
                self.subTest(dims=dims),
                HipQuantizer(Path(os.environ["PUMITA_TEST_ENCODER_DIR"]), table) as enc,
            ):
                for w, gram in ((gate, g), (up, g), (down, h)):
                    for codec in ("h64", "q4"):
                        raw = enc.encode(w, gram, len(x), codec)
                        decoded = decode_matrix(raw, *w.shape, codec, table)
                        self.assertTrue(np.isfinite(decoded).all())
                        self.assertLess(float(np.linalg.norm(decoded - w) / np.linalg.norm(w)), 1.0)
                        if codec == "q4":
                            self.assertEqual(raw, pack_q4_reference(w).tobytes())
