"""Row codec and selection tests independent of the Ember checkpoint."""
import unittest
import numpy as np
from evaluation.ember_tables import pack, unpack, hottest


class TableTests(unittest.TestCase):
    def test_exact_grid_and_layout(self):
        for bits in (2, 4):
            x = np.arange(40, dtype=np.float32) % (1 << bits) - 2
            x = np.stack([x, np.full_like(x, 3.25)])
            data = pack(x, bits)
            self.assertEqual(data.shape, (2, 4 + 5 * bits))
            self.assertEqual(data[0, 4], 228 if bits == 2 else 16)
            np.testing.assert_array_equal(unpack(data, bits), x)

    def test_random(self):
        x = np.random.default_rng(42).normal(size=(100, 40)).astype("f")
        for bits in (2, 4):
            y = unpack(pack(x, bits), bits)
            bound = np.ptp(x, axis=1) / (2 * ((1 << bits) - 1)) + .007
            self.assertTrue(np.all(np.max(abs(y - x), axis=1) <= bound))

    def test_invalid(self):
        for x in (np.zeros((2, 39)), np.full((1, 40), np.nan), np.full((2, 40), 1e6)):
            with self.assertRaises(ValueError):
                pack(x, 4)
        with self.assertRaises(ValueError):
            pack(np.ones((2, 40)), 3)

    def test_frequency_budget_and_ties(self):
        np.testing.assert_array_equal(hottest(np.array([1, 5, 1, 7]), 3), [True, True, False, True])
        with self.assertRaises(ValueError):
            hottest(np.array([0, 1]), 3)

    def test_mixed_roundtrip(self):
        from evaluation.ember_tables import encode_table, decode_table
        x = np.arange(11 * 40, dtype="f").reshape(11, 40)
        for mask in (np.arange(11) % 2 == 0, np.zeros(11, bool), np.ones(11, bool)):
            data = encode_table(x, mask)
            self.assertEqual(len(data), 2 + 14 * 11 + 10 * mask.sum())
            actual = decode_table(data, 11, 40)
            expected = np.where(mask[:, None], unpack(pack(x, 4), 4), unpack(pack(x, 2), 2))
            np.testing.assert_array_equal(actual, expected)
            with self.assertRaises(ValueError):
                decode_table(data[:-1], 11, 40)

    def test_scoring(self):
        import torch
        from evaluation.ember_tables import window_metrics
        ids = torch.tensor([[0, 1, 0]])
        logits = torch.tensor([[[1., 0.], [0., 1.], [9., 7.]]])
        metrics = window_metrics(ids, logits, torch.zeros_like(logits))
        self.assertAlmostEqual(metrics[0, 0], np.log(2), places=6)
        self.assertAlmostEqual(metrics[0, 1], np.e / (np.e + 1) + np.log(2 / (np.e + 1)), places=6)
        self.assertEqual(window_metrics(ids, logits, logits)[0, 1], 0.)

    def test_packed_rows_match_scalar_reader(self):
        import struct
        from evaluation.ember_tables import encode_table, decode_table
        rng = np.random.default_rng(42)
        for width in (40, 128):
            rows = rng.normal(size=(65, width)).astype("f")
            high = rng.random(65) < .25
            buf = encode_table(rows, high)
            decoded = decode_table(buf, len(rows), width)
            offset = (len(rows) + 7) // 8
            for bits in (2, 4):
                for i in range(len(rows)):
                    flag = (buf[i // 8] >> (i % 8)) & 1
                    self.assertEqual(flag, int(high[i]))
                    if bits != 2 + 2 * flag:
                        continue
                    lo, step = struct.unpack_from("<ee", buf, offset)
                    size = width * bits // 8
                    codes = int.from_bytes(buf[offset+4:offset+4+size], "little")
                    vals = [lo + step * ((codes >> (bits * j)) & ((1 << bits) - 1))
                            for j in range(width)]
                    np.testing.assert_array_equal(decoded[i], np.array(vals, dtype="f"))
                    offset += 4 + size
            self.assertEqual(offset, len(buf))

    def test_numeric_limits(self):
        x = np.zeros((1, 40), dtype="f")
        x[0, 0] = 1e-10
        with self.assertRaises(ValueError):
            pack(x, 2)
        buf = pack(np.ones_like(x), 2)
        buf[0, 2:4] = [0, 124]
        with self.assertRaises(ValueError):
            unpack(buf, 2)
