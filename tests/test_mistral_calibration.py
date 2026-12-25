"""Check window integrity and actual capture boundaries without requiring a teacher."""

import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from pumita.adapters import mistral5_nano as nano
from pumita.adapters.mistral5_nano import _release
from pumita.core import ModelSpec
from scripts.mistral_calibration import FORMAT, TEKKEN_SHA256, Capture, read_corpus, sha


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ids = np.array([2021, 2022, 2023], dtype="<u4")
        raw = struct.pack("<5I", 2, 2021, 2022, 1, 2023)
        (self.root / "windows.bin").write_bytes(raw)
        self.meta = dict(
            format=FORMAT,
            corpus_sha256=sha(raw),
            tokenizer_sha256=TEKKEN_SHA256,
            reset_per_row=True,
            tokens=3,
            windows=2,
            max_length=2,
        )
        (self.root / "manifest.json").write_text(json.dumps(self.meta))
        spec = ModelSpec(2, 3, 64, 64, 2, ("up", "down"))
        for ctx in (patch.object(nano, "SPEC", spec), patch.object(_release, "PHYSICAL_LAYER_IDS", (5, 7))):
            ctx.start()
            self.addCleanup(ctx.stop)
        adapter = SimpleNamespace(
            spec=spec, physical_layer_ids=(5, 7), source_identity="mistral5-nano:" + "a" * 64
        )
        self.job = Capture(
            adapter,
            self.root,
            self.root / "record",
            implementation="fixture",
            revision="fixture",
            dtype="bfloat16",
        )
        self.x = np.arange(192, dtype="f").reshape(3, 64)
        self.routes = np.array([[1, 0], [0, 2], [2, 1]])

    def test_interleaved_layers(self):
        self.job.record(5, 0, self.ids[:2], self.x[:2], self.routes[:2])
        self.job.record(7, 0, self.ids, self.x, self.routes)
        self.job.record(5, 1, self.ids[2:], self.x[2:], self.routes[2:])
        dataset = self.job.finish()
        for i in range(2):
            stem = dataset / f"layer-{i:02}"
            record = json.loads(stem.with_suffix(".json").read_bytes())
            self.assertEqual(record["teacher"]["corpus_sha256"], self.meta["corpus_sha256"])
            self.assertEqual(record["physical_layer"], (5, 7)[i])
            self.assertEqual(record["counts"], [2, 2, 2])
            np.testing.assert_array_equal(np.load(stem.with_suffix(".inputs.npy")), self.x)
            np.testing.assert_array_equal(np.load(stem.with_suffix(".ids.npy")), self.routes)

    def test_wrong_boundary_or_incomplete_capture(self):
        for indexes in ([0], [1, 0], [0, 1, 1]):
            with self.assertRaises(ValueError):
                self.job.record(5, 0, self.ids[indexes], self.x[indexes], self.routes[indexes])
        with self.assertRaises(ValueError):
            self.job.record(5, 0, self.ids, self.x, np.zeros_like(self.routes))
        self.job.record(5, 0, self.ids, self.x, self.routes)
        with self.assertRaises(ValueError):
            self.job.record(5, 0, self.ids, self.x, self.routes)
        with self.assertRaises(ValueError):
            self.job.finish()
        self.assertFalse((self.root / "record" / "dataset").exists())

    def test_failed_publication_keeps_input_and_can_retry(self):
        for layer in (5, 7):
            self.job.record(layer, 0, self.ids, self.x, self.routes)
        with patch.object(nano, "write_capture", side_effect=[None, OSError("disk full")]):
            with self.assertRaises(OSError):
                self.job.finish()
        self.assertFalse((self.root / "record" / "dataset").exists())
        self.assertTrue((self.job.finish() / "layer-01.json").exists())
        with self.assertRaises(FileExistsError):
            self.job.finish()

    def test_corrupt_windows(self):
        (self.root / "windows.bin").write_bytes(bytes(20))
        with self.assertRaises(ValueError):
            read_corpus(self.root)
