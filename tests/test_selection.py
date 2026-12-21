"""Private selection tested entirely on synthetic token streams."""
from itertools import chain
from types import SimpleNamespace
import unittest

from evaluation.data import DOMAINS, TOKENIZER, _Index, build_splits
from evaluation.manifest import digest
from evaluation.selection import select_documents


def candidate(i):
    domain = DOMAINS[i % 4]
    return dict(id=str(i), origin=f"origin-{i}", text=f"private {i}", domain=domain,
                language="es" if domain == "prose_es" else "en", source="fixture",
                version="v0", family="test", license="fixture", use_rights="testing",
                redistribution="private")


class Tokenizer:
    def __init__(self, streams):
        self.streams = streams

    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return SimpleNamespace(ids=self.streams.get(text, [int(text.split()[-1]), 8000] * 128))


def window_conflict(origin):
    ids = list(range(10000, 10512))
    start = int(digest([11, "window", origin]), 16) % 257
    ids[start:start+256] = list(range(10)) * 25 + list(range(6))
    return ids


class SelectionTest(unittest.TestCase):
    def test_project_aliases_across_owners_and_history(self):
        index = _Index()
        index.add(dict(id="past", origin="org/Alpha_Beta.git", tokens=[1]), TOKENIZER, historical=True)
        index.add(dict(id="past2", origin="https://github.com/x/thing/", tokens=[2]),
                  TOKENIZER, historical=True)
        for project in ("fork/alpha-beta", "other/ALPHABETA", "new/thing"):
            with self.assertRaisesRegex(ValueError, "project"):
                index.add(dict(candidate(2), origin=project, tokens=[3]*256), TOKENIZER)
        index.add(dict(candidate(2), origin="user/library-2", tokens=[3]*256), TOKENIZER)
        with self.assertRaisesRegex(ValueError, "project"):
            index.add(dict(candidate(6), origin="other/library.2", tokens=[4]*256), TOKENIZER)

    def test_select_and_replay(self):
        history = [dict(id=k, category=k, tokens=[8100]) for k in
                   ("parent", "windows", "readme", "pilot", "capability")]
        history += [dict(id="cal", category="calibration", tokens=[8888]*98304),
                    dict(id="past", category="pilot", tokens=list(range(10))+[0, 1])]
        history.extend(dict(id=f"old-{i}", category="mmlu256", question=f"Old {i}?")
                       for i in range(256))
        tokenizer = Tokenizer({"private 2000": [0]*255, "private 2001": [0]*2049,
                               "private 2002": window_conflict("origin-0"),
                               "private 2003": [8888]*256, "private 1": [1, 8000]*1024})
        prefix = [candidate(2000), candidate(2001), dict(candidate(0), text="private 2002"),
                  candidate(2003), candidate(0), dict(candidate(2004), origin="origin-0")]
        rows = chain(prefix, map(candidate, range(1, 1792)), [None])
        documents, summary = select_documents(rows, history, 11, tokenizer)
        self.assertEqual(documents[0]["text"], "private 0")
        self.assertEqual(len(documents[1]["tokens"]), 2048)
        self.assertEqual(summary, dict(selected=dict.fromkeys(DOMAINS, 448), scanned=1797,
                                       rejected=dict(length=2, overlap=3, quota=0),
                                       pending_conflicts=0))
        result = build_splits(dict(documents=documents, history=history, synthetic=True,
                                   history_evidence={r["category"]: digest(r["category"]) for r in history},
                                   tokenizer_revision=TOKENIZER), 11)
        self.assertEqual(len(result["test"]), 1024)

    def test_fail_closed(self):
        hist = [dict(id="past", tokens=[10])]
        with self.assertRaisesRegex(ValueError, "insufficient"):
            select_documents([candidate(1)], hist, 11, Tokenizer({}))
        for invalid in (dict(license=""), dict(language="es"), dict(domain="bad"),
                        dict(tokens=[1]), dict(origin=None)):
            with self.assertRaisesRegex(ValueError, "schema"):
                select_documents([dict(candidate(0), **invalid)], hist, 11, Tokenizer({}))
        with self.assertRaisesRegex(ValueError, "invalid tokens"):
            select_documents([candidate(1)], hist, 11, Tokenizer({"private 1": [True]*256}))

    def test_atomic_index(self):
        index = _Index()
        index.add(dict(id="past", tokens=list(range(10))+[0, 1]), TOKENIZER, historical=True)
        conflict = window_conflict("origin-1")
        with self.assertRaisesRegex(ValueError, "Jaccard"):
            index.add(dict(candidate(1), tokens=conflict), TOKENIZER,
                      window=list(range(10))*25 + list(range(6)))
        # Same ID, origin, text and full sequence, now without a conflicting window.
        index.add(dict(candidate(1), tokens=conflict), TOKENIZER)
        with self.assertRaisesRegex(ValueError, "32-token"):
            index.add(dict(candidate(2), tokens=conflict+[999]), TOKENIZER)
        index.add(dict(candidate(2), tokens=[8888]*256), TOKENIZER)

    def test_candidate_windows_and_quota(self):
        chunks = [[10000]*4 + list(range(i, i+17)) for i in range(11000, 12200, 100)]
        streams = {}
        for i, parts in ((0, chunks), (4, chunks[::-1])):
            row = candidate(i)
            window = sum(parts, []) + [10000]*4
            start = int(digest([11, "window", row["origin"]]), 16) % 257
            seq = list(range(20000+i*512, 20512+i*512))
            seq[start:start+256] = window
            streams[row["text"]] = seq
        # The second window has the same 5-grams in a different order.
        rows = chain([candidate(0), candidate(4), dict(candidate(4), text="private 2004")],
                     (candidate(i) for i in range(1, 1791) if i != 4),
                     [candidate(1792), candidate(1791)])
        documents, summary = select_documents(rows, [dict(id="past", tokens=[42])], 11,
                                               Tokenizer(streams))
        self.assertEqual(documents[1]["text"], "private 2004")
        self.assertEqual(summary["rejected"], dict(overlap=1, length=0, quota=1))
