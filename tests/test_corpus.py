"""No actual source rows or network access required."""
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from evaluation import corpus
from evaluation.data import DOMAINS, FIELDS
from evaluation.manifest import file_digest
from evaluation.selection import select_documents

CC = "Creative Commons - Attribution Share-Alike - https://creativecommons.org/licenses/by-sa/4.0/"
SITE = "math.stackexchange.com"


def python_file():
    content = "print('sí')\n"
    blob = content.encode()
    oid = hashlib.sha1(b"blob %d\0" % len(blob) + blob).hexdigest()
    row = dict(content=content, ext="py", lang="Python", hexsha=oid, size=len(blob))
    for metric in ("stars", "forks", "issues"):
        for key, value in dict(name="Org/Project", path="src/foo.py",
                               head_hexsha="a"*40, licenses=["MIT"]).items():
            row[f"max_{metric}_repo_{key}"] = value
    return row


class CorpusTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.catalog = corpus._catalog()
        self.rows = {}
        for lang in ("en", "es"):
            self.rows["prose_"+lang] = [
                dict(id=str(i), url=f"https://{lang}.wikipedia.org/wiki/P{i}",
                     title=f"P{i}", text=f"synthetic {lang} {i}") for i in (9, 2)]
        self.rows["math_en"] = [dict(id="7", source="Stack Exchange", text="math",
                                    metadata=dict(site=SITE, license=CC, all_licenses=[CC],
                                                  authors=["A"], url=f"https://{SITE}/questions/7"))]
        self.rows["code"] = [python_file()]
        for domain in DOMAINS:
            self.write(domain)

    def write(self, domain):
        item = self.catalog[domain]
        path = self.root/item["file"]
        if domain.startswith("prose"):
            pq.write_table(pa.Table.from_pylist(self.rows[domain]), path)
        else:
            data = "".join(json.dumps(r)+"\n" for r in self.rows[domain]).encode()
            path.write_bytes(gzip.compress(data) if domain == "math_en" else data)
        item.update(bytes=path.stat().st_size, sha256=file_digest(path))

    def candidates(self):
        return corpus._stream(self.root, self.catalog)

    def test_round_robin_and_rights(self):
        rows = list(self.candidates())
        self.assertEqual(rows, list(self.candidates()))
        self.assertEqual([r["domain"] for r in rows], [*DOMAINS, "prose_en", "prose_es"])
        self.assertEqual(rows[0]["origin"], "https://en.wikipedia.org/wiki/P9")
        self.assertNotEqual(rows[0]["id"], rows[3]["id"])
        self.assertEqual(rows[2]["origin"], "org/project")
        for r in rows:
            self.assertEqual(set(r), set(FIELDS))
            self.assertTrue(all(isinstance(x, str) and x.strip() for x in r.values()))
            if r["domain"] == "code":
                self.assertEqual(r["use_rights"], "local_evaluation_under_reported_repository_license")
                self.assertEqual(r["redistribution"], "conditional_original_license_and_notices")
            else:
                self.assertEqual(r["use_rights"], "local_evaluation_under_declared_cc_by_sa")
                self.assertEqual(r["redistribution"], "conditional_attribution_and_share_alike")
        self.assertEqual([r["license"] for r in rows[:4]],
                         ["CC-BY-SA-3.0", "CC-BY-SA-4.0", "MIT", "CC-BY-SA-3.0"])

    def test_code_license_is_recorded_per_repository(self):
        self.rows["code"] = []
        expected = ["MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"]
        for i, license_id in enumerate(expected + ["unknown"]):
            row = python_file()
            for key in ("stars", "forks", "issues"):
                row[f"max_{key}_repo_name"] = f"Org/Project{i}"
                row[f"max_{key}_repo_licenses"] = [license_id]
            self.rows["code"].append(row)
        self.write("code")
        code = [r for r in self.candidates() if r["domain"] == "code"]
        self.assertEqual([r["license"] for r in code], expected)
        self.assertTrue(all(r["redistribution"] == "conditional_original_license_and_notices"
                            for r in code))

    def test_lock_before_first_row(self):
        with self.assertRaises(ValueError):
            next(corpus.preflight_candidates(self.root))
        for item in self.catalog.values():
            for field, value in (("bytes", 1), ("sha256", "0"*64)):
                original = item[field]
                item[field] = value
                with self.assertRaises(ValueError):
                    next(self.candidates())
                item[field] = original

    def test_reject_invalid_metadata(self):
        for domain, changes in {
            "code": [dict(hexsha="f"*40), dict(size=1), dict(max_stars_repo_path="../foo.py"),
                     dict(max_stars_repo_head_hexsha="0"*40), dict(max_stars_repo_name="n"),
                     dict(max_forks_repo_licenses=["GPL-3.0"]), dict(max_stars_repo_licenses=["MIT", "ISC"])],
            "math_en": [dict(authors=[]), dict(authors=["Unknown"]), dict(license="MIT"),
                        dict(all_licenses=[CC, "other"]), dict(site="other"), dict(url="bad")],
            "prose_en": [dict(id="0"), dict(url="https://en.wikipedia.org.example/wiki/X"),
                         dict(title=""), dict(text="  ")]
        }.items():
            row = self.rows[domain][0]
            key = "metadata" if domain == "math_en" else None
            self.rows[domain] = [dict(row, metadata={**row[key], **change}) if key
                                 else {**row, **change} for change in changes]
            self.write(domain)
            self.assertFalse(any(r["domain"] == domain for r in self.candidates()))

    def test_missing_schema(self):
        for domain in DOMAINS:
            rows = self.rows[domain]
            self.rows[domain] = [{"unexpected": "field"}]
            self.write(domain)
            with self.assertRaises(ValueError):
                list(self.candidates())
            self.rows[domain] = rows
            self.write(domain)

    def test_selection_consumes_candidates(self):
        counts = iter(range(10, 16))
        tokenizer = SimpleNamespace(encode=lambda text, **kw: SimpleNamespace(ids=[next(counts)]*256))
        with self.assertRaisesRegex(ValueError, "insufficient independent origins.*'prose_es': 2"):
            select_documents(self.candidates(), [dict(id="prior", tokens=[1])], 3, tokenizer)

    def test_consistent_but_unsafe_metadata(self):
        self.rows["code"] = []
        for key, value in (("path", "../test.py"), ("name", "a-/test"), ("head_hexsha", "0"*40),
                           ("licenses", ["MIT", "ISC"]), ("licenses", ["GPL-3.0"])):
            row = python_file()
            for metric in ("stars", "forks", "issues"):
                row[f"max_{metric}_repo_{key}"] = value
            self.rows["code"].append(row)
        self.write("code")
        self.assertFalse(any(r["domain"] == "code" for r in self.candidates()))

    def test_wiki_schema_type(self):
        for row in self.rows["prose_es"]:
            row["id"] = int(row["id"])
        self.write("prose_es")
        with self.assertRaisesRegex(ValueError, "schema"):
            list(self.candidates())
