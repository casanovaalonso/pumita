import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import reference  # noqa: E402


class TestLoadRawDtypes(unittest.TestCase):
    def test_router_biases_float32(self):
        # Regression check for router_biases stored as F32 [512] (2048 bytes).
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bias"
            p.write_bytes(torch.arange(512, dtype=torch.float32).numpy().tobytes())
            got = reference._bf16_file(p, torch.float32, [512])
            self.assertEqual(got.dtype, torch.float32)
            self.assertEqual(got.shape, torch.Size([512]))
            self.assertEqual(got[-1].item(), 511.0)
    def test_uint8_and_bf16(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "codes"; p.write_bytes(bytes(range(6)))
            self.assertEqual(reference._bf16_file(p, torch.uint8, [2, 3]).tolist(),
                             [[0, 1, 2], [3, 4, 5]])
            q = Path(td) / "w"; q.write_bytes(b"\x00" * 8)
            self.assertEqual(reference._bf16_file(q, torch.bfloat16, [4]).shape, torch.Size([4]))
    def test_rms_cases(self):
        cases = reference.make_cases(torch.ones(1, reference.DIM))
        self.assertEqual(set(cases), {"seed42", "seed43", "seed44", "zeros", "impulse", "saturation"})
        for name, case in cases.items():
            if name == "zeros":
                self.assertTrue(torch.all(case["shortcut"] == 0) and torch.all(case["shared_input"] == 0))
            else:
                for key in ("shortcut", "shared_input"):
                    self.assertAlmostEqual(case[key].float().square().mean().sqrt().item(), 1.0, places=5)


class TestCompareGenerations(unittest.TestCase):
    def _make(self, root):
        cases = {}
        for prec in ("fp32", "bf16"):
            for name in ("seed42", "seed43", "seed44", "zeros", "impulse", "saturation"):
                key = f"{prec}/{name}"
                stages = {"routed/ids": list(range(10))}
                paths = ["inputs/shortcut", "inputs/shared_input", "routed/logits",
                         "routed/coefficients", "routed/latent", "routed/mixture",
                         "routed/normed", "routed/output", "shared/w1",
                         "shared/activation", "shared/output", "sum"]
                paths.extend(f"routed/experts/{i:02d}_{i}/{op}" for i in range(10)
                             for op in ("w1", "activation", "w2"))
                for rel in paths:
                    stages[rel] = reference._save_tensor(root / key, rel, torch.zeros(1))
                cases[key] = {"stages": stages}
        (root / "index.json").write_text(json.dumps(
            {"data_dir": str(root), "lamq": "x", "cases": cases}), encoding="utf-8")

    def test_comparison_checks_files_and_indices(self):
        with tempfile.TemporaryDirectory() as td:
            a, b = Path(td) / "a", Path(td) / "b"
            self._make(a)
            self._make(b)
            self.assertTrue(reference.compare_generations(a, b)["ok"])
            nested = b / "fp32/index.json"
            nested.write_text("{}")
            with self.assertRaises(AssertionError):
                reference.compare_generations(a, b)
            nested.unlink()
            for root in (a, b):
                (root / "fp32/seed42/sum").write_bytes(b"bad")
                with self.assertRaisesRegex(AssertionError, "fp32/seed42/sum"):
                    reference.compare_generations(a, b)
            for root in (a, b):
                (root / "fp32/seed42/sum").unlink()
            with self.assertRaisesRegex(AssertionError, "fp32/seed42/sum"):
                reference.compare_generations(a, b)

    def test_empty_indices_cannot_prove_reproducibility(self):
        with tempfile.TemporaryDirectory() as td:
            for d in ("a", "b"):
                (Path(td) / d).mkdir()
                (Path(td) / d / "index.json").write_text('{"cases": {}}')
            with self.assertRaises(AssertionError):
                reference.compare_generations(Path(td) / "a", Path(td) / "b")

    def test_nonfinite_intermediate(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(AssertionError):
                reference._save_tensor(td, "routed/w1", torch.tensor([float("inf")]))


if __name__ == "__main__":
    unittest.main()
