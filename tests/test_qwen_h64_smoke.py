"""Protocol failures must invalidate H64 generation even on exit code zero."""
import hashlib
import io
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_h64_smoke as smoke


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.case = dict(name="test", prompt=[1]*128, length=2,
                         sha256=hashlib.sha256(struct.pack("<2i", 0, 42)).hexdigest())
        self.data = (b"INFO quant=Trellis-H64-2.25 expert_slots=10240 spill_experts=0 spec=1\n"
                     b"READY 1024 stop\nRESUME 0\nPP 128 128 34 44\nREUSED 0\nT 0\nT 42\n"
                     b"DONE 2 128 100 1 length 0 0 0 0 0 0 0 0.0 128 0 2\n")

    def exercise(self, data, code=0):
        self.child = Mock(stdout=io.BytesIO(data), stdin=io.BytesIO())
        self.child.wait.return_value = code
        with patch.object(smoke, "cases", return_value=[self.case]):
            return smoke.exercise(self.child, io.BytesIO())

    def test_locked_fixture(self):
        cases = smoke.cases()
        self.assertEqual([len(c["prompt"]) for c in cases], [128]*5)
        self.assertEqual([c["length"] for c in cases], [64]+[512]*4)
        self.assertTrue(all(0 <= i < 248320 for c in cases for i in c["prompt"]))

    def test_runtime_family(self):
        self.assertTrue(smoke.valid_runtime(["70226.2"], False))
        self.assertTrue(smoke.valid_runtime(["70253.21"], False))
        self.assertTrue(smoke.valid_runtime(["60450.10"], True))
        for bad in ([], ["60450.10"], ["60551.38"], ["70126.2"], ["70226.2"]*2):
            self.assertFalse(smoke.valid_runtime(bad, False))

    def test_single_zero_is_legal(self):
        self.assertEqual(self.exercise(self.data)[0]["count"], 2)
        self.assertTrue(self.child.stdin.getvalue().endswith(b"\nQUIT\n"))

    def test_fail_closed(self):
        for old, new in ((b"T 42", b"T 0"), (b"T 42", b"T -1"), (b"T 42", b"T 41"),
                         (b"T 42", b"ERR dropped"), (b"T 42", b"T 42\nT 7"),
                         (b"100 1 length", b"100 nan length"), (b"REUSED 0", b"REUSED 1"),
                         (b"length", b"stop"), (b"128 0 2", b"128 1 2"),
                         (b"spec=1", b"spec=2"), (b"spill_experts=0", b"spill_experts=1")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.exercise(self.data.replace(old, new))
        for data, code in ((self.data, 1), (self.data+b"T 1\n", 0), (self.data[:100], 0)):
            with self.assertRaises(ValueError):
                self.exercise(data, code)
