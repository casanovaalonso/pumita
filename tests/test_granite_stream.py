import unittest

import numpy as np
from evaluation.granite_stream import windows, gram_sweep
from evaluation.granite_pairs import sweep


class Stream(unittest.TestCase):
    def test_tail(self):
        lengths = np.array([3, 129, 128, 1])
        ids = np.arange(lengths.sum())
        batches = list(windows(ids, lengths, np.array([1, 0, 1, 1], bool), 2))
        np.testing.assert_array_equal(np.concatenate([x[m] for x,m,d in batches]),
                                      np.r_[ids[:3], ids[132:]])
        self.assertEqual([int(d) for _,_,ds in batches for d in ds], [0,1,2])
        full = list(windows(ids, lengths, np.ones(4,bool), 3))
        np.testing.assert_array_equal(np.concatenate([x[m] for x,m,d in full]), ids)
        self.assertEqual([int(d) for _,_,ds in full for d in ds], [0,1,1,2,3])

    def test_exact_selection(self):
        rng = np.random.default_rng(42)
        err = rng.normal(size=(6, 3, 4, 101))
        err[0,:,1] = err[0,:,0]
        x = err.transpose(1,0,2,3).reshape(3,24,101)
        gram = sum(a @ a.transpose(0,2,1) for a in np.split(x,[32,81],axis=2))
        for joint in (False, True):
            pairs = [(5,0),(2,3),(1,4)]
            expected = sweep(err, pairs, joint)
            chosen, energy = gram_sweep(gram, pairs, joint)
            np.testing.assert_array_equal(chosen, expected)
            ref = err[np.arange(6)[:,None],np.arange(3),chosen].sum(axis=0)
            self.assertAlmostEqual(energy, float((ref**2).sum()), places=8)
