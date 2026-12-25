import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
import qwen_h64_mixed_encode as mixed


class MixedExportTests(unittest.TestCase):
    def setUp(self):
        # Ties break by expert ID. The most frequent ID need not be first on disk.
        self.counts = [8192]*256
        self.counts[0] -= 2
        self.counts[5] += 2
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = Path(self.tmp.name)/"layer-00.bin"
        self.down = {1: self.matrix(1), 5: self.matrix(-2)}

    @staticmethod
    def matrix(value):
        return np.full((2048, 512), value, dtype="<f4").view("<u2")[:, 1::2].copy()

    def test_equal_budgets_include_headers(self):
        a = mixed.matrix_budget(96, 0)
        self.assertEqual(a, mixed.matrix_budget(64, 16))
        self.assertEqual(a["expert_bytes"], 10066391040)
        self.assertEqual(a["bpw"], 2.5 + 2**-16)

    def test_three_tiers_preserve_projection_order(self):
        gate, up = self.matrix(3).T, self.matrix(-4).T
        gu = np.broadcast_to(np.vstack([gate, up]), (256, 1024, 2048))
        r = mixed.encode_layer(self.down, self.counts, 2, mixed.oracle, self.dest, full=1, gu=gu)
        self.assertEqual(r["ids"], [1, 5])
        self.assertEqual(r["full_ids"], [5])
        for path, key, pair in [(self.dest, "sha256", self.down.values()),
                                (self.dest.with_name("gu-00.bin"), "gu_sha256", (gate, up))]:
            payload = b"".join(mixed.oracle(mixed.bf16(x)).tobytes() for x in pair)
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(hashlib.sha256(payload).hexdigest(), r[key])

    def test_corruption_and_quota_rejected(self):
        def corrupt(w):
            data = mixed.oracle(w)
            data[-1, -1] ^= 1
            return data
        for n in (0, 256, True):
            with self.assertRaises(ValueError):
                mixed.encode_layer(self.down, self.counts, n, corrupt, self.dest)
        with self.assertRaises(ValueError):
            mixed.encode_layer(self.down, self.counts, 2, corrupt, self.dest, full=3)
        with self.assertRaises(AssertionError):
            mixed.encode_layer(self.down, self.counts, 2, corrupt, self.dest)
        self.assertFalse((self.dest.parent/"manifest.json").exists())


if __name__ == "__main__":
    unittest.main()
