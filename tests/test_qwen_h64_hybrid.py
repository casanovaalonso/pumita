"""Hybrid checks use recorded protocol fields, without a GPU."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'experiments/trellis_hip'))
from qwen_h64_hybrid import checked_request, summarize


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.lines = ['T 995', 'P 995 -1 995:-1 1:-2 2:-3 3:-4 4:-5',
                      'DONE 1 128 10 5 length 0 0 0 120 320 0 0 0.0 128 0 1']

    def test_bad_evidence(self):
        checked_request(self.lines, 1)
        for key, value in ((9, '320'), (10, '319'), (12, '1'), (15, '1'), (3, 'nan')):
            fields = self.lines[2].split()
            fields[key] = value
            with self.subTest(field=key), self.assertRaises(ValueError):
                checked_request(self.lines[:2]+[' '.join(fields)], 1)
        for bad in (['T 0', self.lines[1].replace('995', '0'), self.lines[2]],
                    [self.lines[0], self.lines[1].replace('4:-5', '4:nan'), self.lines[2]]):
            with self.assertRaises(ValueError):
                checked_request(bad, 1)

    def test_parity_precedes_timing(self):
        row = {key: checked_request(self.lines, 1) for key in ('warm', 'English0')}
        row['workers'] = 5
        with self.assertRaises(ValueError):
            summarize([row, row, dict(row, workers=4), row])
        self.assertEqual(summarize([row]*4)['B']['misses'], [200, 200])
        for key in ('ids', 'hits', 'printed_scores'):
            other = deepcopy(row)
            other['warm'][key] = None
            with self.assertRaises(ValueError):
                summarize([row, row, other, row])
