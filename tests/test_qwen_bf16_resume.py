"""Cross-layer lineage checks for a restarted teacher."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
from qwen_bf16_run import check_chain


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.base = dict(index_sha256="b"*64, revision="a"*40, fit_sha256="c"*64,
                         batch=16, teacher="teacher", torch="torch", transformers="transformers", tokens=262144)
        self.write(0)
        self.write(1)

    def write(self, i, **override):
        row = dict(self.base, layer=i, residual_sha256=str(i)*64,
                   parent_residual=str(i-1)*64 if i else None)
        row.update(override)
        (self.folder/f"layer-{i:02}.json").write_text(json.dumps(row))

    def test_chain(self):
        self.assertEqual(check_chain(self.folder, self.base, 16, self.base["fit_sha256"]), 2)

    def test_production_requires_matching_teacher_build(self):
        def check():
            return check_chain(self.folder, self.base, 16, self.base["fit_sha256"], teacher_hip="a"*64)
        (self.folder/"layer-01.json").unlink()
        with self.assertRaises(ValueError):
            check()
        self.write(0, torch="2.9.1+rocm7.2.1", hip_runtime=70253211, hip_sha256="a"*64)
        self.assertEqual(check(), 1)
        for key, value in (("torch", "2.9.1+rocmsdk20260116"), ("hip_runtime", 70226024),
                           ("hip_sha256", "b"*64)):
            provenance = dict(torch="2.9.1+rocm7.2.1", hip_runtime=70253211, hip_sha256="a"*64)
            self.write(0, **{**provenance, key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                check()

    def test_gap(self):
        self.write(3)
        with self.assertRaises(ValueError):
            check_chain(self.folder, self.base, 16, self.base["fit_sha256"])

    def test_incompatible_teacher(self):
        for kwargs in (dict(parent_residual="f"*64), dict(layer=0), dict(batch=2),
                       dict(torch="other"), dict(residual_sha256=""), dict(teacher="other")):
            self.write(1, **kwargs)
            with self.assertRaises(ValueError):
                check_chain(self.folder, self.base, 16, self.base["fit_sha256"])

    def test_reject_equal_values_with_wrong_json_types(self):
        for key, value in (("layer", False), ("batch", 16.0), ("tokens", 262144.0),
                           ("teacher", 1), ("torch", ["torch"]), ("transformers", {})):
            self.write(0, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_chain(self.folder, self.base, 16, self.base["fit_sha256"])

    def test_reject_malformed_receipts_with_value_error(self):
        path = self.folder/"layer-00.json"
        for value in (None, [], "receipt", 42):
            path.write_text(json.dumps(value))
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "JSON object"):
                check_chain(self.folder, self.base, 16, self.base["fit_sha256"])
        for value in (None, 42, [], "invalid"):
            self.write(0, residual_sha256=value)
            with self.subTest(residual=value), self.assertRaisesRegex(ValueError, "residual digest"):
                check_chain(self.folder, self.base, 16, self.base["fit_sha256"])
        self.write(0)
        record = json.loads(path.read_bytes())
        del record["residual_sha256"]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "residual digest"):
            check_chain(self.folder, self.base, 16, self.base["fit_sha256"])

    def test_reject_duplicate_receipt_keys(self):
        path = self.folder/"layer-00.json"
        record = path.read_text()
        path.write_text(record[:-1] + ', "layer": 0}')
        with self.assertRaisesRegex(ValueError, "duplicate JSON key"):
            check_chain(self.folder, self.base, 16, self.base["fit_sha256"])


    def test_require_explicit_null_parent_for_first_layer(self):
        path = self.folder/"layer-00.json"
        record = json.loads(path.read_bytes())
        del record["parent_residual"]
        path.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "Incompatible capture chain"):
            check_chain(self.folder, self.base, 16, self.base["fit_sha256"])
