import hashlib
import json
from pathlib import Path
import unittest

from evaluation.moe_corpus import DOMAINS, _Index, runs, select


class CorpusTest(unittest.TestCase):
    def test_short_previous_and_repeated_windows(self):
        class Source:
            def encode(self, text, add_special_tokens):
                self.ids = list(range(256 * int(text), 256 * (int(text) + 1)))
                return self

        def encode(data):
            i = int(data)
            return [5 if i == 6 else i] * (255 if i == 1 else 256)

        rows = [dict(id=str(i), text=str(i), origin=f"x/r{i}", domain=d)
                for i, d in enumerate([DOMAINS[0]] * 3 + list(DOMAINS[:3]) +
                                      [DOMAINS[-1]] * 2)]
        previous = [dict(id="0", tokens=[2] * 256)]
        chosen = select(rows, _Index(), Source(), encode, previous, 1)
        self.assertEqual([r["id"] for r, _ in chosen], ["3", "4", "5", "7"])
        with self.assertRaisesRegex(ValueError, "Insufficient documents"):
            select(rows[:-1], _Index(), Source(), encode, previous, 1)

    @unittest.skipUnless(Path("build/expanded-data/strict/originals.json").exists(), "local corpus absent")
    def test_local_manifest(self):
        root = Path("build/expanded-data/strict")
        raw = json.loads((root / "originals.json").read_bytes())
        old = json.loads(Path("build/moe35-data/originals.json").read_bytes())["records"]
        rows = raw["records"]
        self.assertEqual([r["domain"] for r in rows], list(DOMAINS) * 512)
        for key in ("id", "sha256", "tokens"):
            keys = {str(r[key]) for r in rows}
            self.assertEqual(len(keys), len(rows))
            self.assertTrue(keys.isdisjoint(str(r[key]) for r in old))
        self.assertEqual(len({r["origin"] for r in rows}), len(rows))
        seen = set().union(*(runs(r["tokens"]) for r in old))
        h = hashlib.sha256()
        for i, row in enumerate(rows):
            current = runs(row["tokens"])
            self.assertTrue(seen.isdisjoint(current))
            seen.update(current)
            data = (root / "docs" / f"{i:04d}.txt").read_bytes()
            self.assertEqual(hashlib.sha256(data).hexdigest(), row["sha256"])
            self.assertEqual(len(row["tokens"]), 256)
            self.assertGreaterEqual(row["length"], 256)
            h.update(data + b"\n")
        self.assertEqual(h.hexdigest(), raw["sha256"])
