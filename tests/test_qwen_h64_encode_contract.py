"""CPU rejection checks before an H64 encoder can prepare GPU state."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_h64 as h64


class EncodeContractTests(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        self.weights = np.ones((2, 1, 2), dtype="f")
        self.gram = np.repeat(np.eye(2, dtype="f")[None], 2, axis=0)
        self.batch = patch.object(h64, "BATCH", 2)
        self.batch.start()
        self.addCleanup(self.batch.stop)

    def reject(self, counts, gram=None):
        with self.assertRaises(ValueError):
            h64.encode(self.session, self.weights,
                       self.gram if gram is None else gram, counts)
        self.session.prepare_moments.assert_not_called()
        self.session.prepare_batch.assert_not_called()
        self.session.encode_batch.assert_not_called()

    def test_invalid_counts_never_prepare_session(self):
        for counts in ([-1, 2], [1., 2.], [True, False], [1], [[1, 2]],
                       [0, 0x100000000], [np.nan, 2]):
            with self.subTest(counts=counts):
                self.reject(counts)

    def test_corrupt_moments_never_prepare_session(self):
        for bad in (self.gram[:, :, :1], self.gram[:1], self.gram.astype("i"),
                    self.gram.astype("complex64")):
            with self.subTest(shape=bad.shape, dtype=bad.dtype):
                self.reject([1, 2], bad)
        for value in (np.nan, np.inf, -np.inf):
            bad = self.gram.copy()
            bad[0, 0, 0] = value
            with self.subTest(value=value):
                self.reject([1, 2], bad)

    def test_unseen_expert_and_uint32_limit_preserve_contract(self):
        self.session.encode_batch.return_value = np.zeros((2, 1, 18), dtype="u1")
        with patch.object(h64, "SIZE", 18):
            packed, _ = h64.encode(self.session, self.weights, self.gram,
                                   np.array([0, 0xffffffff], dtype="u4"),
                                   device_adaptive=True)
        self.assertEqual(packed.shape, (2, 1, 18))
        args, kwargs = self.session.prepare_moments.call_args
        np.testing.assert_array_equal(args[0], self.gram)
        np.testing.assert_array_equal(args[1], [1, 0xffffffff])
        self.assertEqual(kwargs, {"adaptive": True})


if __name__ == "__main__":
    unittest.main()
