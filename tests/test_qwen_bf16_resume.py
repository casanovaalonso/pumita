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
