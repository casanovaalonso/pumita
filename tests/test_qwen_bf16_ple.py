"""Tiny CPU fixtures for the 128-part Qwen4 PLE embedding."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.trellis_hip import qwen_bf16_ple as ple


class ShardedEmbeddingTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.enterContext(patch.object(ple, "_ROWS", 3))
        # Arbitrary bfloat16 bit patterns, including signed zeros and NaNs.
        self.bits = np.arange(128 * 3 * 128, dtype="<u2").reshape(128, 3, 128)
        self.write(1, range(1, 128, 2))
        self.write(2, range(126, -1, -2))

    def write(self, file_id, parts, dtype="BF16", overlap=False):
        payload = bytearray()
        header = {}
        for i in parts:
            name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{i}.weight"
            lo = 0 if overlap else len(payload)
            payload.extend(self.bits[i].tobytes())
            header[name] = dict(dtype=dtype, shape=[3, 128], data_offsets=[lo, lo + self.bits[i].nbytes])
        encoded = json.dumps(header, sort_keys=True).encode()
        encoded += b" " * (-len(encoded) % 8)
        path = self.root / f"model-{file_id:05d}-of-00002.safetensors"
        path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + payload)
        return path

    def test_numeric_order_and_exact_bf16(self):
        with torch.device("meta"):
            table = ple.ShardedEmbedding(self.root)
        self.assertEqual(table.weight.device.type, "cpu")
        self.assertFalse(table.state_dict())
        self.assertEqual(table.num_embeddings, 384)
        self.assertEqual(table.embedding_dim, 128)
        expected = torch.from_numpy(self.bits.reshape(-1, 128)).view(torch.int16)
        for ids in (torch.arange(384).reshape(2, 16, 12).transpose(1, 2),
                    torch.tensor([[383, 1, 2, 3, 30, 2, 300, 383]]).repeat(1025, 1),
                    torch.empty((2, 0), dtype=torch.long), torch.tensor(300)):
            actual = table(ids)
            self.assertEqual(actual.dtype, torch.bfloat16)
            self.assertEqual(actual.device.type, "cpu")
            self.assertTrue(torch.equal(actual.view(torch.int16), expected[ids]))

    def test_invalid_queries(self):
        table = ple.ShardedEmbedding(self.root)
        for i in (-1, 384):
            with self.assertRaises(IndexError):
                table(torch.tensor([0, i]))
        for ids in (torch.tensor([1.]), torch.tensor([1], dtype=torch.int32),
                    torch.empty(1, dtype=torch.long, device="meta")):
            with self.assertRaises(TypeError):
                table(ids)

    def test_bad_checkpoint(self):
        self.write(1, range(1, 127, 2))
        with self.assertRaisesRegex(ValueError, "expected 128"):
            ple.ShardedEmbedding(self.root)
        self.write(1, [0, 1])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            ple.ShardedEmbedding(self.root)
        self.write(1, range(1, 128, 2), dtype="F16")
        with self.assertRaisesRegex(ValueError, "invalid PLE"):
            ple.ShardedEmbedding(self.root)
        self.write(1, range(1, 128, 2), overlap=True)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            ple.ShardedEmbedding(self.root)
        path = self.write(1, range(1, 128, 2))
        table = ple.ShardedEmbedding(self.root)
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "invalid PLE"):
            ple.ShardedEmbedding(self.root)
        with self.assertRaises(EOFError):
            table(torch.tensor(383))


if __name__ == "__main__":
    unittest.main()
