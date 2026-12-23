"""Half-open time intervals for active wave observations."""
import unittest
import numpy as np
from wave_trace import overlap


class Intervals(unittest.TestCase):
    def test_tied_ends_and_gaps(self):
        r = overlap(np.array([[10,14],[12,14],[14,15],[16,18]], dtype="uint64"), 2)
        self.assertEqual(r["peak"], 2)
        self.assertEqual(r["span_ticks"], 8)
        self.assertEqual(r["mean"], 9/8)
        self.assertEqual(r["peak_fraction"], 1.)
        self.assertEqual(r["mean_fraction"], 9/16)
        self.assertEqual(r["full_fraction"], .25)

    def test_incomplete_or_impossible(self):
        for intervals in [[[0,0]], [[4,3]], [[1,3],[2,5]], []]:
            with self.assertRaises(ValueError):
                overlap(np.asarray(intervals, dtype="uint64"), 1)


if __name__ == "__main__":
    unittest.main()
