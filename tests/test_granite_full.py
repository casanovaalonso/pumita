import unittest

from scripts.granite_full import chunks


class FullCorpus(unittest.TestCase):
    def test_tail_and_boundaries(self):
        self.assertEqual(list(chunks([1, 2, 3, 4, 5], 2)), [[1, 2], [3, 4], [5]])
        self.assertEqual(list(chunks([], 2)), [])
        self.assertEqual(list(chunks([1, 2], 2)), [[1, 2]])
