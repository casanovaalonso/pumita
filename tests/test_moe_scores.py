import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.moe_scores import read_capture, score_pair
from evaluation.score import DocumentScores


class TestPair(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "scores.bin"
        self.ids = [i % 3 for i in range(256)]
        self.meta = {"tokens": self.ids, "id": "test", "domain": "code"}
        self.hashes = {"vocab": "a"*64, "teacher": "b"*64, "candidate": "c"*64}
        self.save(self.path, np.zeros((127, 3)))

    def save(self, path, values):
        path.write_bytes(struct.pack("<4I256i", 3, 256, 128, 127, *self.ids)
                         + values.astype("<f4").tobytes())

    def test_self(self):
        result = DocumentScores()
        score_pair(result, self.path, self.path, self.meta, self.hashes)
        self.assertAlmostEqual(result.metrics()["mean_kl"], 0)
        self.assertAlmostEqual(result.metrics()["teacher_ppl"], 3)

    def test_direction(self):
        other = self.path.with_name("student.bin")
        self.save(other, np.tile(np.log([0.75, 0.125, 0.125]), (127, 1)))
        result = DocumentScores()
        score_pair(result, self.path, other, self.meta, self.hashes)
        expected = np.mean(np.log((1/3)/np.array([0.75, 0.125, 0.125])))
        self.assertAlmostEqual(result.metrics()["mean_kl"], expected, places=6)

    def test_bad_ids_and_truncation(self):
        with self.assertRaisesRegex(ValueError, "vocabulary size"):
            read_capture(self.path, self.ids, 4)
        with self.assertRaises(ValueError):
            read_capture(self.path, self.ids[::-1])
        self.path.write_bytes(self.path.read_bytes()[:-1])
        with self.assertRaises(ValueError):
            read_capture(self.path, self.ids)
