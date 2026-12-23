"""Bounds and format checks for local AMD RDF traces."""
from struct import pack
import unittest

from rgp_counters import counters


class TraceTest(unittest.TestCase):
    def trace(self, version=1, compressed=0):
        payload = pack("<2d", 0., 25.) + b"NameDescription"
        h = pack("<6I", 0, 0, 0, 1, 4, 11)
        index = pack("<16sII5Q", b"DerivedSpmCtr", compressed, version, 32, len(h),
                     32+len(h), len(payload), 0)
        return pack("<8sIIQQ", b"AMD_RDF ", 3, 0, 32+len(h)+len(payload), 64) + h + payload + index

    def test_valid(self):
        rows = counters(self.trace())
        self.assertEqual(rows[0]["name"], "Name")
        self.assertEqual(rows[0]["samples"], [0., 25.])

    def test_reject(self):
        for bad in (b"", self.trace()[:-1], self.trace(version=2), self.trace(compressed=1)):
            with self.assertRaises(ValueError):
                counters(bad)


if __name__ == "__main__":
    unittest.main()
