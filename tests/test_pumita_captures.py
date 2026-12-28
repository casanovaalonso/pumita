"""Array producers and calibration need no quantizer, model runtime or device."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pumita.adapters.arrays import ArrayAdapter, example, write_routes
from pumita.calibration import calibrate, load_stats
from pumita.core import ModelSpec


class CaptureBoundaryTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.spec = ModelSpec(1, 3, 64, 128, 2)
        self.x = np.ones((2, 64), dtype=np.float32)
        self.ids = np.array([[0, 1], [1, 2]], dtype=np.int32)

    def test_external_routes_are_bound_to_the_source(self):
        source, dataset = self.root / "source", self.root / "teacher"
        example(source, self.spec, dataset=dataset)
        self.assertFalse((source / "routes-0.npz").exists())
        self.assertFalse((dataset / "moe.json").exists())
        adapter = ArrayAdapter(source, dataset)
        combined = self.root / "combined"
        example(combined, self.spec)
        self.assertEqual(adapter.identity, ArrayAdapter(combined, combined).identity)
        real = self.root / "replacement"
        write_routes(real, self.spec, 0, self.x, self.ids)
        different = ArrayAdapter(source, real)
        self.assertNotEqual(different.identity, adapter.identity)
        with patch.object(different, "weights", side_effect=AssertionError("encoding during calibration")):
            stats = calibrate(different, self.root / "stats.json")
        self.assertEqual(stats.counts, [[1, 2, 1]])
        self.assertEqual(stats, load_stats(self.root / "stats.json"))

    def test_refuse_replacement_and_invalid_inputs_before_writing(self):
        dataset = self.root / "teacher"
        for layer, x, ids in (
            (True, self.x, self.ids),
            (1, self.x, self.ids),
            (0, self.x * np.inf, self.ids),
            (0, self.x.astype(np.float64), self.ids),
            (0, self.x, self.ids[:, :1]),
            (0, self.x, self.ids + 1),
            (0, self.x, np.zeros_like(self.ids)),
        ):
            with self.subTest(layer=layer), self.assertRaises(ValueError):
                write_routes(dataset, self.spec, layer, x, ids)
            self.assertFalse(list(dataset.glob("*.npz")))
        path = write_routes(dataset, self.spec, 0, self.x, self.ids)
        original = path.read_bytes()
        with self.assertRaises(FileExistsError):
            write_routes(dataset, self.spec, 0, self.x * 2, self.ids)
        self.assertEqual(path.read_bytes(), original)

    def test_interrupted_producer_leaves_no_capture_or_temporary_file(self):
        dataset = self.root / "teacher"
        with patch("pumita.adapters.arrays.np.savez", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                write_routes(dataset, self.spec, 0, self.x, self.ids)
        self.assertEqual(list(dataset.iterdir()), [])
        self.assertTrue(write_routes(dataset, self.spec, 0, self.x, self.ids).is_file())
