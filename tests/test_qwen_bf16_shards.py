"""Synthetic, offline checks for the Qwen4 BF16 shard inventory."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_bf16_shards as q


class Shards(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / ".cache/huggingface/download"
        self.cache.mkdir(parents=True)
        self.out = self.root / "inventory.json"
        self.files = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
        self.gu, self.down, self.router = [
            "model.language_model.layers.0.mlp." + suffix
            for suffix in ("experts.gate_up_proj", "experts.down_proj", "gate.weight")]
        self.arrays = {self.gu: np.arange(64, dtype="<u2").reshape(8, 4, 2),
                       self.down: np.arange(32, dtype="<u2").reshape(8, 2, 2),
                       self.router: np.arange(16, dtype="<u2").reshape(8, 2)}
        self.index = {"metadata": {"total_size": 224},
                      "weight_map": {self.gu: self.files[0], self.down: self.files[1], self.router: self.files[0]}}
        patch = mock.patch.multiple(q, SHARDS=2, LAYERS=1, EXPERTS=8, WIDTH=2, MID=2,
                                    ROUTER_SHA256=hashlib.sha256(self.arrays[self.router]).hexdigest())
        patch.start()
        self.addCleanup(patch.stop)
        self.write("config.json", {"model_type": "qwen4_moe", "text_config": {
            "num_hidden_layers": 1, "num_experts": 8, "moe_intermediate_size": 2,
            "num_experts_per_tok": 8, "hidden_size": 2, "dtype": "bfloat16"}})
        self.shard(0)

    def write(self, name, data):
        if isinstance(data, dict):
            data = json.dumps(data).encode()
            etag = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        else:
            etag = hashlib.sha256(data).hexdigest()
        (self.root / name).write_bytes(data)
        (self.cache / (name + ".metadata")).write_text(f"{q.REVISION}\n{etag}\n1.0\n", encoding="utf-8")

    def shard(self, i):
        data, header = b"", {"__metadata__": {"format": "pt"}}
        for key in ((self.router, self.gu), (self.down,))[i]:
            a = self.arrays[key]
            header[key] = {"shape": a.shape, "dtype": "BF16", "data_offsets": [len(data), len(data) + a.nbytes]}
            data += a.tobytes()
        raw = json.dumps(header).encode()
        self.write(self.files[i], len(raw).to_bytes(8, "little") + raw + data)

    def test_partial_resume_and_mapped_order(self):
        (self.root / "download.incomplete").write_bytes(b"unfinished")
        partial = q.verify_inventory(self.root, self.out, partial=True)
        self.assertFalse(partial["complete"])
        self.assertEqual(list(partial["shards"]), [self.files[0]])
        with self.assertRaisesRegex(ValueError, "incomplete"):
            q.verify_inventory(self.root, self.out)
        with self.assertRaises(ValueError):
            q.layer_weights(self.root, partial, 0)
        self.shard(1)
        self.write(q.INDEX, self.index)
        with mock.patch.object(q, "_digest", wraps=q._digest) as digest:
            full = q.verify_inventory(self.root, self.out)
            self.assertTrue(full["complete"])
            self.assertEqual(q.load_inventory(self.root, self.out), full)
            self.assertEqual(digest.call_count, 1)
        maps = q.layer_weights(self.root, full, 0)
        for obj, key in zip(maps, (self.gu, self.down, self.router), strict=True):
            self.assertIsInstance(obj, np.memmap)
            self.assertFalse(obj.flags.writeable)
            self.assertEqual(obj.dtype, np.dtype("<u2"))
            np.testing.assert_array_equal(obj, self.arrays[key])

    def test_corruption_after_verification(self):
        self.shard(1)
        self.write(q.INDEX, self.index)
        full = q.verify_inventory(self.root, self.out)
        with (self.root / self.files[0]).open("ab") as f:
            f.write(b"x")
        with self.assertRaisesRegex(ValueError, "stale"):
            q.load_inventory(self.root, self.out)
        with self.assertRaisesRegex(ValueError, "stale"):
            q.layer_weights(self.root, full, 0)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            q.verify_inventory(self.root, self.out, partial=True)

    def test_revision_and_metadata_integrity(self):
        path = self.cache / (self.files[0] + ".metadata")
        path.write_text(path.read_text().replace(q.REVISION, "0" * 40))
        with self.assertRaisesRegex(ValueError, "revision"):
            q.verify_inventory(self.root, self.out, partial=True)
        (self.root / "config.json").write_bytes(b"{}")
        with self.assertRaisesRegex(ValueError, "ETag"):
            q.verify_inventory(self.root, self.out, partial=True)

    def test_wrong_router_order_or_expert_shape(self):
        self.shard(1)
        self.write(q.INDEX, self.index)
        self.arrays[self.router] = self.arrays[self.router][::-1]
        self.shard(0)
        with self.assertRaisesRegex(ValueError, "expert order"):
            q.verify_inventory(self.root, self.out)
        self.arrays[self.gu] = self.arrays[self.gu].reshape(4, 8, 2)
        self.shard(0)
        with self.assertRaisesRegex(ValueError, "geometry"):
            q.verify_inventory(self.root, self.out)

    def test_incomplete_or_inconsistent_index(self):
        self.shard(1)
        self.index["weight_map"][self.router] = self.files[1]
        self.write(q.INDEX, self.index)
        with self.assertRaisesRegex(ValueError, "disagree"):
            q.verify_inventory(self.root, self.out)
        del self.index["weight_map"][self.router]
        self.write(q.INDEX, self.index)
        with self.assertRaisesRegex(ValueError, "expert/router"):
            q.verify_inventory(self.root, self.out, partial=True)

    def test_offsets_and_payload_accounting(self):
        self.shard(1)
        self.index["metadata"]["total_size"] += 1
        self.write(q.INDEX, self.index)
        with self.assertRaisesRegex(ValueError, "total_size"):
            q.verify_inventory(self.root, self.out)
        path = self.root / self.files[0]
        self.write(path.name, path.read_bytes().replace(b"[32, 160]", b"[31, 159]"))
        with self.assertRaisesRegex(ValueError, "offsets"):
            q.verify_inventory(self.root, self.out)


if __name__ == "__main__":
    unittest.main()
