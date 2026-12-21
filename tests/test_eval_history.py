import os
import tempfile
import unittest
from pathlib import Path

from evaluation.history import checked_digest, validate_mmlu, match_tokens, build_history


class TestHistory(unittest.TestCase):
    def test_pinned_readme_fixture(self):
        from evaluation.history import _historical_readme
        path = Path(__file__).resolve().parents[1] / "refs/qwen3-ppl/README.md.fixture"
        raw = path.read_bytes()
        self.assertEqual(_historical_readme(raw), raw)

    def test_jaccard_isolated_readme(self):
        from evaluation.data import _Index
        from evaluation.history import _record_stream
        chunks = [[10000]*4 + list(range(i, i+17)) for i in range(11000, 12200, 100)]
        a = sum(chunks, []) + [10000]*4
        b = sum(reversed(chunks), []) + [10000]*4
        history = []
        _record_stream(history, "readme", "example", a + list(range(20000, 20768)), 4)
        candidate = dict(id="candidate", tokens=b)
        control = _Index()
        control.add(history[0], "test", historical=True)
        control.add(candidate, "test")
        index = _Index()
        for row in history:
            index.add(row, "test", historical=True)
        with self.assertRaisesRegex(ValueError, "Jaccard"):
            index.add(candidate, "test")

    def test_readme_drift(self):
        from evaluation.history import _historical_readme
        with self.assertRaises(ValueError):
            _historical_readme(b"changed\n")

    def test_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "ids"
            path.write_bytes(b"old")
            expected = checked_digest(path)
            path.write_bytes(b"new")
            with self.assertRaises(ValueError):
                checked_digest(path, expected)

    def test_stale_capture(self):
        match_tokens([[1, 2]], [[1, 2]], "parent")
        for changed in ([[1, 3]], [1, 2], [[1., 2.]]):
            with self.assertRaises(ValueError):
                match_tokens(changed, [[1, 2]], "parent")

    def test_changed_mmlu(self):
        indices = list(range(256))
        report = dict(rows=indices, seed=0, prompt_tokens=29791,
                      dataset_sha256="d", inputs_sha256="i", subjects=["s"]*256)
        validate_mmlu(report, indices, "d", "i", ["s"]*256)
        for override in (dict(rows=indices[::-1]), dict(seed=1), dict(inputs_sha256="x"),
                         dict(dataset_sha256="x"), dict(prompt_tokens=29790), dict(subjects=[])):
            with self.assertRaises(ValueError):
                validate_mmlu(report | override, indices, "d", "i", ["s"]*256)

    def test_no_evidence_without_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                build_history(Path(folder))

@unittest.skipUnless(os.environ.get("V01_HISTORY_REPLAY") == "1",
                     "opt in to local historical CPU replay")
class TestLocalHistory(unittest.TestCase):
    def test_receive_and_reject_renamed(self):
        from evaluation.data import build_splits, FIELDS
        sources = build_history()
        with self.assertRaisesRegex(ValueError, "insufficient independent origins"):
            build_splits(dict(sources, documents=[]), 11)
        original = next(row for row in sources["history"] if row["id"] == "cal-general-0")
        renamed = dict.fromkeys(FIELDS, "renamed")
        renamed.update(language="en", domain="prose_en", text=original["text"],
                       tokens=original["tokens"])
        with self.assertRaisesRegex(ValueError, "duplicate text"):
            build_splits(dict(sources, documents=[renamed]), 11)
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file("build/Qwen3-8B/tokenizer.json")
        previous = next(row for row in sources["history"] if row["category"] == "mmlu256")
        intro, *options, answer = previous["text"].rsplit("\n", 5)
        self.assertEqual([opt[:3] for opt in options], ["A. ", "B. ", "C. ", "D. "])
        text = "\n".join([intro, *[k + ". " + v[3:] for k, v in zip("ABCD", reversed(options))],
                          answer])
        task = dict(renamed, domain="mmlu", question=previous["question"], text=text,
                    subject=intro.splitlines()[0].split("about ")[1].rstrip(".").replace(" ", "_"),
                    choices=[v[3:] for v in reversed(options)],
                    tokens=tok.encode(text, add_special_tokens=False).ids)
        with self.assertRaisesRegex(ValueError, "duplicate question"):
            build_splits(dict(sources, documents=[], tasks=[task]), 11)

    def test_historical_windows_and_lf(self):
        from unittest.mock import patch
        original = Path.read_bytes
        sources = build_history()
        rows = {r["id"]: r["tokens"] for r in sources["history"]}
        for name, count in (("README.md", 4), ("README.md-lf", 4), ("heldout.txt", 16),
                            ("LDLQ", 64), ("LDLQ49k", 192), ("LDLQ98k", 384)):
            with self.subTest(name=name):
                windows = [rows.get(f"{name}-chunk-{i}", []) for i in range(count)]
                self.assertEqual(list(map(len, windows)), [256]*count)
                self.assertEqual(sum(windows, []), rows[name][:count*256])

        def lf(path):
            data = original(path)
            return data.replace(b"\r\n", b"\n") if path.name.removesuffix(".fixture") == "README.md" else data

        with patch.object(Path, "read_bytes", lf):
            self.assertEqual(build_history()["history_evidence"], sources["history_evidence"])
