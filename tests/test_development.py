"""Synthetic-only tests for the V01 handoff between evaluator and developer."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.data import DOMAINS, TOKENIZER, FIELDS, _entry
from evaluation.development import load_view, validate_view
from evaluation.manifest import digest, write_once


def example():
    rows = []
    for i in range(768):
        ids = [i] * 256
        row = dict.fromkeys(FIELDS, "fixture")
        row.update(id=f"id-{i}", origin=f"doc-{i}", domain=DOMAINS[i % 4], tokens=ids)
        rows.append(_entry(row, 11, TOKENIZER, False))
    data = dict(fit=rows[:512], dev=rows[512:])
    hashes = {k: digest(v) for k, v in data.items()}
    return dict(data, hashes=dict(hashes, sources=digest(1), test=digest(2), tasks=digest([])))


def lock(view):
    return dict(status="approved_for_evaluation", approved_manifest_sha256=digest(3),
                approved_view_sha256=digest(view), hashes=view["hashes"])


class DevelopmentTests(unittest.TestCase):
    def test_digest_before_decode_and_no_override(self):
        v = example()
        with TemporaryDirectory() as root:
            path = Path(root) / "view.json"
            write_once(path, v)
            with patch("evaluation.development.catalog", return_value=lock(v)):
                self.assertEqual(load_view(str(path)), v)
                path.write_bytes(b"not even JSON")
                with self.assertRaisesRegex(ValueError, "digest"):
                    load_view(path)
                path.write_text(json.dumps({**v, "test": []}))
                with self.assertRaisesRegex(ValueError, "digest"):
                    load_view(path)

    def test_forgery_or_stale_approval(self):
        v = example()
        for change in (dict(status="blocked"), dict(approved_manifest_sha256=""),
                       dict(hashes={}), dict(approved_view_sha256=digest(1))):
            with self.assertRaises(ValueError):
                validate_view(v, {**lock(v), **change})
        other = deepcopy(v)
        other["hashes"]["test"] = digest(4)
        with self.assertRaises(ValueError):
            validate_view(other, lock(v))

    def test_reject_unsafe_view_even_if_signed(self):
        for mutation in ("extra", "nested", "short", "token", "order", "duplicate", "revision", "hash"):
            v = example()
            fit, dev = v["fit"], v["dev"]
            if mutation == "extra":
                v["test"] = []
            if mutation == "nested":
                fit[0]["test"] = []
            if mutation == "short":
                dev.pop()
            if mutation == "token":
                fit[0]["tokens"][0] += 1
            if mutation == "order":
                fit[0], fit[1] = fit[1], fit[0]
            if mutation == "duplicate":
                dev[0]["origin"] = fit[0]["origin"]
            if mutation == "revision":
                dev[0]["tokenizer_revision"] = "other"
            v["hashes"].update(fit=digest(fit), dev=digest(dev))
            if mutation == "hash":
                v["hashes"]["fit"] = digest(0)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                validate_view(v, lock(v))
