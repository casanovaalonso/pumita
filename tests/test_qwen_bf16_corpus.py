from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.trellis_hip import qwen_bf16_corpus as corpus


def record(start=0, origin="one/library"):
    return dict(id=str(start), domain="prose_en", origin=origin,
                sha256=sha256(str(start).encode()).hexdigest(),
                length=256, tokens=list(range(start, start + 256)))


class CorpusTests(unittest.TestCase):
    def test_exact_little_endian_and_invalid_ids(self):
        tokens = [0, 248319] + [1]*254
        data = corpus.pack(tokens)
        self.assertEqual(len(data), 1024)
        self.assertEqual(data[:8], bytes(4) + (248319).to_bytes(4, "little"))
        for invalid in [tokens[:-1], tokens + [1], *([t] + tokens[1:] for t in (-1, 248320, True, 2.0))]:
            with self.assertRaises(ValueError):
                corpus.pack(invalid)

    def test_overlap_at_window_end_and_project_alias(self):
        first = record()
        for change, msg in [({"origin": "  ONE/library "}, "origin"),
                            ({"origin": "https://github.com/two/Library.git"}, "project"),
                            ({"id": first["id"]}, "id"), ({"original_sha256": first["sha256"]}, "sha256"),
                            ({"tokens": [500]*224 + first["tokens"][:32]}, "32-token")]:
            block = corpus.Exclusions()
            block.add(first, corpus.pack(first["tokens"]))
            second = dict(record(500, "two/new"), **change)
            with self.assertRaisesRegex(ValueError, msg):
                block.add(second, corpus.pack(second["tokens"]))
        second["tokens"] = [500]*225 + first["tokens"][:31]
        block.add(second, corpus.pack(second["tokens"]))

    def test_text_order_tokenizer_and_aggregate(self):
        row = record()
        manifest = dict(records=[row], sha256=sha256(b"0\n").hexdigest())

        def verify(text=b"0", encode=None):
            return corpus.materialize("fit", manifest, [text], corpus.Exclusions(), encode)

        self.assertEqual(verify(encode=lambda _: row["tokens"]), corpus.pack(row["tokens"]))
        with self.assertRaisesRegex(ValueError, "source text"):
            verify(b"1")
        for wrong in (row["tokens"][::-1], row["tokens"] + [1]):
            with self.assertRaisesRegex(ValueError, "Tokenizer mismatch"):
                verify(encode=lambda _: wrong)
        row["domain"] = "code"
        with self.assertRaisesRegex(ValueError, "domain order"):
            verify()
        row["domain"] = "prose_en"
        manifest["sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "aggregate"):
            verify()

    def test_pins_and_fresh_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "example"
            data = corpus.pack(record()["tokens"])
            report = dict(fit=dict(file="fit.i32", sha256=sha256(data).hexdigest()))
            corpus.export(out, {"fit": data}, report)
            with self.assertRaises(FileExistsError):
                corpus.export(out, {"fit": b"changed"}, report)
            self.assertEqual((out / "fit.i32").read_bytes(), data)
            self.assertEqual(json.loads((out / "manifest.json").read_bytes()), report)
            with patch.object(corpus, "BUILD", root), patch.object(corpus, "PINS", {"example/fit.i32": "0"*64}):
                with self.assertRaisesRegex(ValueError, "source digest"):
                    corpus.pinned("example/fit.i32")

    @unittest.skipUnless(all((corpus.BUILD / p).is_file() for p in corpus.PINS), "private traces absent")
    def test_local_strict_corpus(self):
        arrays, report = corpus.prepare()
        for name, count in (("fit", 1024), ("eval", 2048)):
            self.assertEqual(len(arrays[name]), count * 256 * 4)
            self.assertEqual(report[name]["sha256"], corpus.EXPECTED[name])
            self.assertEqual(report[name]["windows"], count)
        self.assertEqual(report["previous_fit"]["removed"],
                         ["general:406402", "math:45815", "math:78744", "math:98158"])


if __name__ == "__main__":
    unittest.main()
