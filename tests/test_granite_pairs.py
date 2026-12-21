import unittest

import numpy as np

from evaluation.granite_pairs import match, choose


class Pairs(unittest.TestCase):
    def test_ties_and_pairing(self):
        active = np.array([[1, 0, 1, 0], [1, 1, 0, 0], [1, 0, 1, 0]], dtype=bool)
        self.assertEqual(match(active), [(0, 2), (1, 3)])
        zero = np.zeros((4, 1))
        self.assertEqual(choose(zero, zero, np.zeros(1)), (0, 0))

    def test_cross_term(self):
        a = np.array([[1.], [3.], [4.], [5.]])
        b = np.array([[1.], [-3.], [7.], [9.]])
        self.assertEqual(choose(a, b, None), (0, 0))
        self.assertEqual(choose(a, b, np.zeros(1)), (1, 1))
        self.assertEqual(choose(a, b, np.array([-2.])), (0, 0))

    def test_direct_oracle(self):
        rng = np.random.default_rng(42)
        for _ in range(10):
            a, b = rng.normal(size=(2, 4, 20))
            residual = rng.normal(size=20)
            _, i, j = min((sum((a[i]+b[j]+residual)**2), i, j)
                          for i in range(4) for j in range(4))
            self.assertEqual(choose(a, b, residual), (i, j))
