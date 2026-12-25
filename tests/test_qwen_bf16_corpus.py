from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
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


class PortableExportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "corpus"
        self.fit = corpus.pack(list(range(256))) + bytes(1023 * corpus.WINDOW.size)
        self.eval_data = corpus.pack([42]*256) * 2048
        arrays = dict(fit=self.fit, eval=self.eval_data)
        pins = {k: sha256(v).hexdigest() for k, v in arrays.items()}
        self.report = dict(tokenizer="synthetic", tokenizer_dll_sha256="b"*64,
                           source_sha256={"source": "a"*64}, domain_cycle=list(corpus.DOMAINS))
        for name, data in arrays.items():
            self.report[name] = dict(file=f"{name}.i32", windows=len(data)//1024, sha256=pins[name])
        digest = corpus.export(self.root, arrays, self.report)
        self.enterContext(patch.object(corpus, "EXPECTED", pins))
        self.enterContext(patch.object(corpus, "EXPORT_MANIFEST_SHA256", digest))

    def test_portable_and_historical_modes_are_separate(self):
        with patch.object(corpus, "prepare", side_effect=FileNotFoundError("historical inputs")), \
                patch.object(corpus, "COMPAT", self.root / "manifest.json"):
            self.assertEqual(corpus.verify_export(self.root), self.report)
            args = ["corpus", "--out", str(self.root)]
            with patch("sys.argv", args + ["--verify-export"]), redirect_stdout(StringIO()) as out:
                corpus.main()
            self.assertIn("export only", out.getvalue())
            for flags in (["--verify"], ["--tokenizer", "fake"]):
                with patch("sys.argv", args + ["--verify-export", *flags]), redirect_stderr(StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        corpus.main()
                    self.assertNotEqual(exc.exception.code, 0)
        with patch.object(corpus, "prepare", side_effect=FileNotFoundError("historical inputs")), \
                patch.object(corpus, "COMPAT", self.root / "absent"), \
                patch("sys.argv", args + ["--verify"]), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(FileNotFoundError, "historical inputs"):
                corpus.main()

    def test_explicit_historical_source_is_used(self):
        source = self.root / "historical"
        args = ["corpus", "--out", str(self.root), "--verify", "--source-build", str(source)]
        def check_source(_encode, build):
            self.assertEqual(build, source)
            raise FileNotFoundError("historical inputs")
        with patch.object(corpus, "BUILD", corpus.BUILD), patch.object(corpus, "prepare", side_effect=check_source), \
                patch("sys.argv", args), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(FileNotFoundError, "historical inputs"):
                corpus.main()
        with patch("sys.argv", ["corpus", "--verify-export", "--source-build", str(source)]), \
                redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            corpus.main()

    def test_missing_and_truncated_files(self):
        for name in ("manifest.json", "fit.i32", "eval.i32"):
            with self.subTest(name=name):
                path = self.root / name
                data = path.read_bytes()
                path.unlink()
                with self.assertRaises(FileNotFoundError):
                    corpus.verify_export(self.root)
                path.write_bytes(data[:-1])
                with self.assertRaisesRegex(ValueError, name):
                    corpus.verify_export(self.root)
                path.write_bytes(data)

    def test_swapped_splits_changed_bytes_and_reordered_rows(self):
        fit, dev = self.root / "fit.i32", self.root / "eval.i32"
        fit.write_bytes(self.eval_data)
        dev.write_bytes(self.fit)
        with self.assertRaisesRegex(ValueError, "fit.i32.*bytes"):
            corpus.verify_export(self.root)
        fit.write_bytes(self.fit)
        dev.write_bytes(self.eval_data[:-1] + b"1")
        with self.assertRaisesRegex(ValueError, "eval.i32.*SHA-256"):
            corpus.verify_export(self.root)
        dev.write_bytes(self.eval_data)
        fit.write_bytes(self.fit[1024:] + self.fit[:1024])
        with self.assertRaisesRegex(ValueError, "fit.i32.*SHA-256"):
            corpus.verify_export(self.root)
        self.report["fit"]["sha256"] = corpus.file_digest(fit)
        (self.root / "manifest.json").write_text(json.dumps(self.report, sort_keys=True, separators=(",", ":")))
        with self.assertRaisesRegex(ValueError, "manifest.json"):
            corpus.verify_export(self.root)

    def test_manifest_changes_even_with_intact_payloads(self):
        for field, value in (("domain_cycle", list(reversed(corpus.DOMAINS))),
                             ("tokenizer", "other"), ("tokenizer_dll_sha256", "c"*64),
                             ("source_sha256", {}), ("fit", dict(self.report["fit"], file="../other"))):
            with self.subTest(field=field):
                altered = dict(self.report, **{field: value})
                (self.root / "manifest.json").write_text(json.dumps(altered, sort_keys=True, separators=(",", ":")))
                with self.assertRaisesRegex(ValueError, "manifest.json"):
                    corpus.verify_export(self.root)


if __name__ == "__main__":
    unittest.main()
