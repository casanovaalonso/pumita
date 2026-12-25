"""Bounded BF16 reference probes must never become full-sweep receipts."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))


class ProbeTest(unittest.TestCase):
    def test_isolated_directory_and_window_selection(self):
        from qwen_bf16_reference import selection
        tokens = np.arange(24, dtype="<i4").reshape(6, 4)
        root = Path("test")
        base, full, group = selection(root, tokens, 2, 3, False)
        probe, short, export = selection(root, tokens, 2, 3, True)
        self.assertEqual(base, root/"reference")
        self.assertNotEqual(base, probe)
        self.assertNotEqual(selection(root, tokens, 1, 3, True)[0], probe)
        self.assertEqual(len(short), 3)
        np.testing.assert_array_equal(full[group], short[export])
        for start,count in ((-1,2), (1,0), (3,4)):
            with self.assertRaises(ValueError):
                selection(root, tokens, start, count, True)

    def test_cpu_export_matches_known_logits(self):
        import torch
        from qwen_bf16_reference import export_rows
        from qwen_bf16_metrics import compare
        tokens = np.array([[0, 1, 0, 1]], dtype="<i4")
        # A zero head gives log(1/2) for both vocabulary entries.
        head = torch.zeros((2, 3), dtype=torch.bfloat16)
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/"scores.bin"
            export_rows(np.zeros((1, 4, 3), dtype="<u2"), tokens, head, dst, first=1)
            stats = compare(dst, dst, tokens, first=1, vocab=2)
            self.assertEqual(stats["positions"], 2)
            self.assertAlmostEqual(stats["ppl_candidate"], 2.0)
            with self.assertRaises(FileExistsError):
                export_rows(np.zeros((1, 4, 3), dtype="<u2"), tokens, head, dst, first=1)
