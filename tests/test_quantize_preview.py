import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import quantize as q


class Preflight(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.corpus = self.root / "sample.txt"
        self.corpus.write_bytes(b"one\r\n \t\r\ntwo\n")
        self.output = self.root / "result.gguf"
        self.reader = SimpleNamespace(
            alignment=32, data_offset=512, fields={
                "general.architecture": SimpleNamespace(contents=lambda: "qwen4exp"),
                "qwen4exp.expert_used_count": SimpleNamespace(contents=lambda: 8)},
            tensors=[SimpleNamespace(name=name, shape=(128, 128))
                     for name in ("blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_shexp.weight")])
        self.targets = {t.name: (128, 36) for t in self.reader.tensors}

    def test_routing(self):
        self.assertEqual(q.activation_budget(self.reader, self.targets, self.corpus),
                         2 * 256 * 4 * 128 * (8 + 1))
        self.corpus.write_bytes(b" \n")
        with self.assertRaises(ValueError):
            q.activation_budget(self.reader, self.targets, self.corpus)

    def test_dry_run_and_low_space(self):
        with patch.object(q.gguf, "GGUFReader", return_value=self.reader), \
             patch.object(q, "select", return_value=self.targets), \
             patch.object(q, "native") as native, \
             patch.object(q.shutil, "disk_usage", return_value=SimpleNamespace(free=100000)):
            q.convert(self.corpus, self.output, dry_run=True)
            with self.assertRaisesRegex(ValueError, "Insufficient"):
                q.convert(self.corpus, self.output, self.corpus)
            native.assert_not_called()
            self.assertFalse(self.output.exists())
