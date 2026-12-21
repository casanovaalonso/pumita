"""Offline checks with synthetic CPU tensors only."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import source_logits as src
sys.path.pop(0)


class SourceTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_tokens(self):
        path = self.root / "tokens.bin"
        ids = np.arange(256, dtype="<i4")
        path.write_bytes(ids.tobytes())
        np.testing.assert_array_equal(src.read_tokens(path), ids)
        for bad in (ids[:-1], np.append(ids, 1).astype("<i4"), ids - 1, ids + 151936):
            path.write_bytes(bad.tobytes())
            with self.assertRaises(ValueError):
                src.read_tokens(path)

    def test_positions_and_exclusive_output(self):
        y = torch.arange(256 * 3, dtype=torch.float32).reshape(1, 256, 3)
        path = self.root / "out.bin"
        src.write_logits(path, src.window(y), 3)
        self.assertEqual(path.read_bytes(), np.arange(384, 765, dtype="<f4").tobytes())
        with self.assertRaises(FileExistsError):
            src.write_logits(path, src.window(y) + 1, 3)
        self.assertEqual(path.read_bytes(), np.arange(384, 765, dtype="<f4").tobytes())
        for bad in (y[:, :126], src.window(y) + np.nan, src.window(y)[:, :, :2],
                    torch.full((1, 127, 3), 1e100, dtype=torch.float64)):
            with self.assertRaises(ValueError):
                src.write_logits(self.root / "bad", bad, 3)
            self.assertFalse((self.root / "bad").exists())

    def test_full_shape_before_sampling(self):
        key = "output.weight"
        a = torch.zeros((6, 3), dtype=torch.bfloat16)
        save_file({"lm_head.weight": a}, self.root / "tiny.safetensors")
        source = src.SourceWeights(self.root, {"lm_head.weight": "tiny.safetensors"})
        for shape in ((5, 3), (7, 3), (6, 4)):
            for kind in (src.TYPE.BF16, src.TYPE.F32):
                raw = np.zeros(shape, dtype="<f4")
                if kind == src.TYPE.BF16:
                    raw = np.zeros(shape, dtype="<u2").view(np.uint8)
                t = SimpleNamespace(data=raw, tensor_type=kind)
                with self.subTest(shape=shape, kind=kind), self.assertRaisesRegex(ValueError, "Shape"):
                    src.compare(source, {key: t})

    def test_source_rows_and_conversion(self):
        keys = src.mapping()
        self.assertEqual(len(set(keys.values())), 399)
        self.assertEqual(keys["blk.35.attn_output.weight"], "model.layers.35.self_attn.o_proj.weight")
        self.assertEqual(keys["blk.7.ffn_gate.weight"], "model.layers.7.mlp.gate_proj.weight")
        key = "output.weight"
        a = torch.arange(15).reshape(5, 3).bfloat16()
        save_file({"lm_head.weight": a}, self.root / "tiny.safetensors")
        source = src.SourceWeights(self.root, {"lm_head.weight": "tiny.safetensors"})
        torch.testing.assert_close(source.read(key, slice(1, 3)), a[1:3].float())
        torch.testing.assert_close(source.read(key, [4, 0, 4]), a[[4, 0, 4]].float())
        raw = a.view(torch.uint8).numpy().copy()
        t = SimpleNamespace(data=raw, tensor_type=src.TYPE.BF16)
        sample = src.compare(source, {key: t})
        self.assertEqual(sample["different"], 0)
        raw[-1, -1] = 0
        sample = src.compare(source, {key: t})
        self.assertEqual(sample["different"], 1)
        self.assertEqual(sample["max_abs"], 14.)
        self.assertEqual(sample["worst_tensor"], key)
        t.tensor_type = src.TYPE.F32
        t.data = a.float().numpy()
        self.assertEqual(src.compare(source, {key: t})["different"], 0)
        t.tensor_type = src.TYPE.Q4_0
        with self.assertRaises(ValueError):
            src.compare(source, {key: t})

    def test_inherited_forward_uses_source(self):
        # A zero residual branch leaves the embeddings unchanged. The head
        # projects their first three coordinates after final RMS normalization.
        class OneLayer(src.SourceModel):
            def __init__(self, source):
                self.source = source
                self.device = "cpu"
                self.depth = 1
                self.tensors = {key: SimpleNamespace(name=key, tensor_type=src.TYPE.BF16)
                                for key in source.names}
                self.tensors["output.weight"].data = np.empty((3, 0))

        weights = {"model.embed_tokens.weight": torch.eye(3, 4096),
                   "model.norm.weight": torch.ones(4096),
                   "lm_head.weight": torch.eye(3, 4096)}
        shapes = dict(attn_norm=(4096,), attn_q=(4096, 4096), attn_k=(1024, 4096),
                      attn_v=(1024, 4096), attn_q_norm=(128,), attn_k_norm=(128,),
                      attn_output=(4096, 4096), ffn_norm=(4096,), ffn_gate=(2, 4096),
                      ffn_up=(2, 4096), ffn_down=(4096, 2))
        names = src.mapping()
        for key, shape in shapes.items():
            weights[names[f"blk.0.{key}.weight"]] = torch.zeros(shape, dtype=torch.bfloat16)
        save_file({k: w.bfloat16() for k, w in weights.items()}, self.root / "one.safetensors")
        model = OneLayer(src.SourceWeights(self.root, dict.fromkeys(weights, "one.safetensors")))
        ids = torch.tensor([[2, 1, 2, 0]])
        out = model.logits(model.forward(ids))
        expected = torch.eye(3)[ids] / (1 / 4096 + 1e-6)**.5
        torch.testing.assert_close(out, expected)
