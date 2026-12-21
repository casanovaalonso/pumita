import json
from pathlib import Path
import unittest

import numpy as np

from scripts.granite_data import DOMAINS, grams, hashed

ROOT = Path(__file__).resolve().parents[1]


class GraniteDataTest(unittest.TestCase):
    def test_grams(self):
        self.assertEqual(grams([1, 2, 3], 2), {(1, 2), (2, 3)})
        self.assertEqual(grams([1], 2), set())

    @unittest.skipUnless((ROOT / "build/granite-data-21.npz").exists(), "local arrays absent")
    def test_frozen_partition(self):
        manifest = json.loads((ROOT / "docs/validacion-amd/granite-datos.json").read_bytes())
        ids, origins, windows = set(), set(), set()
        with np.load(ROOT / "build/granite-data-21.npz", allow_pickle=False) as data:
            self.assertEqual(set(data.files), {"fit", "dev"})
            for split in ("fit", "dev"):
                array = data[split]
                self.assertEqual(array.shape, (64, 128))
                self.assertEqual(array.dtype, np.dtype("<i8"))
                self.assertEqual(hashed(array.tobytes()), manifest["arrays_sha256"][split])
                rows = manifest["rows"][split]
                self.assertEqual([r["domain"] for r in rows], [d for d in DOMAINS for _ in range(16)])
                for row, tokens in zip(rows, array, strict=True):
                    self.assertNotIn(row["id"], ids)
                    self.assertNotIn(row["origin"], origins)
                    self.assertEqual(hashed(tokens.tobytes()), row["granite_tokens_sha256"])
                    current = grams(tokens.tolist())
                    self.assertFalse(windows & current)
                    ids.add(row["id"])
                    origins.add(row["origin"])
                    windows |= current


if __name__ == "__main__":
    unittest.main()
