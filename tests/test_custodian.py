"""Exercise the evaluator side with no real documents, questions or model weights."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from evaluation.custodian import release
from evaluation.manifest import digest, file_digest
from test_development import example, lock


class CustodianTest(unittest.TestCase):
    def setUp(self):
        self.view = example()
        self.pin = lock(self.view)
        self.pin["selection_sha256"] = digest({"scanned": 42})
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name) / "delivery"

    def test_only_view_and_aggregate_records(self):
        with (patch("evaluation.custodian.reconstruct", return_value=(self.view, {"scanned": 42})),
              patch("evaluation.custodian.catalog", return_value=self.pin)):
            release("fixtures", self.out)
            self.assertEqual({f.name for f in self.out.iterdir()},
                             {"view.json", "runtime.json", "summary.json"})
            self.assertEqual(file_digest(self.out / "view.json"), self.pin["approved_view_sha256"])
            s = json.loads((self.out / "summary.json").read_bytes())
            self.assertEqual(s["runtime_sha256"], file_digest(self.out / "runtime.json"))
            for key in ("test", "sources", "tasks", "history"):
                self.assertNotIn(key, json.loads((self.out / "view.json").read_bytes()))
            with self.assertRaises(FileExistsError):
                release("fixtures", self.out)

    def test_forbid_previous_or_changed_partition(self):
        with (patch("evaluation.custodian.reconstruct", return_value=(self.view, {"selected": {"test": [1]}})),
              patch("evaluation.custodian.catalog", return_value=self.pin), self.assertRaises(ValueError)):
            release("fixtures", self.out)
        self.assertFalse(self.out.exists())
        with (patch("evaluation.custodian.reconstruct", return_value=(self.view, {"test": []})),
              patch("evaluation.custodian.catalog", return_value=self.pin), self.assertRaises(ValueError)):
            release("fixtures", self.out)
        self.assertFalse(self.out.exists())
        with (patch("evaluation.custodian.reconstruct", return_value=(self.view, {})),
              patch("evaluation.custodian.catalog", side_effect=[self.pin, {}]), self.assertRaises(ValueError)):
            release("fixtures", self.out)
        self.assertFalse(self.out.exists())
        with patch("evaluation.custodian.reconstruct", return_value=(self.view, {})):
            for change in (dict(status="blocked"), dict(approved_view_sha256=digest(8))):
                with patch("evaluation.custodian.catalog", return_value={**self.pin, **change}), self.assertRaises(ValueError):
                    release("fixtures", self.out)
                self.assertFalse(self.out.exists())
