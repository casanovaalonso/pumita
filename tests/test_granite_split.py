import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.granite_split import partition
from scripts import granite_split as split


def h(s):
    return hashlib.sha256(s.encode()).digest()


class SplitTest(unittest.TestCase):
    def test_transitive_cross_domain(self):
        groups = [h(x) for x in ("a", "a", "b", "c", "d")]
        hashes = [h(x) for x in ("x", "y", "y", "z", "w")]
        result = partition(groups, hashes)
        expected = int.from_bytes(min(hashes[:3])[:8], "big") % 100 == 0
        self.assertEqual(list(result[:3]), [int(expected)] * 3)
        self.assertEqual(result.dtype, np.uint8)
        components = partition(groups, hashes, components=True)
        self.assertEqual(len(set(components.tolist())), 3)
        self.assertEqual(components[0], components[2])

    def test_deterministic(self):
        groups = [h(str(i)) for i in range(1000)]
        hashes = [h("text" + str(i)) for i in range(1000)]
        np.testing.assert_array_equal(partition(groups, hashes), partition(groups, hashes))

    def test_build_and_reject_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for domain in split.COUNTS:
                path = root / f"{domain}-0000.npz"
                np.savez(path, ids=np.array([1, 2], dtype="<u2"),
                         lengths=np.array([2], dtype="<i8"), sizes=np.array([3], dtype="<i8"),
                         groups=np.array([h(domain)], dtype="V32"),
                         hashes=np.array([h("shared")], dtype="V32"))
                meta = dict(offset=0, rows=1, tokens=2, utf8=3, field=split.FIELDS[domain],
                            source=split.SOURCES[domain], tokenizer=split.TOKENIZER,
                            sha256=split.file_hash(path))
                path.with_suffix(".json").write_text(json.dumps(meta))
            with patch.dict(split.COUNTS, dict.fromkeys(split.COUNTS, 1)):
                totals = split.build(root, root / "labels.npz")
                self.assertEqual(sum(sum(v["rows"] for v in d.values()) for d in totals.values()), 3)
                with np.load(root / "labels.npz") as labels:
                    self.assertEqual(len({int(labels[f"{d}-0000"][0]) for d in split.COUNTS}), 1)
                (root / "math-0000.npz").write_bytes(b"corrupt")
                with self.assertRaises(ValueError):
                    split.build(root, root / "other.npz")


if __name__ == "__main__":
    unittest.main()
