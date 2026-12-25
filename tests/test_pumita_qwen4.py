"""CPU-only adapter checks using real tiny BF16 safetensors and teacher receipts."""

import json
import sys
import tempfile
import unittest
from hashlib import sha1, sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pumita.adapters import qwen4 as q
from pumita.adapters.qwen4 import _captures as c
from pumita.adapters.qwen4 import _shards as s
from pumita.core import ExpertSpec, ModelSpec


class Qwen4AdapterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "model"
        self.source.mkdir()
        self.capture = self.root / "captures"
        self.capture.mkdir()
        self.cache = self.source / ".cache/huggingface/download"
        self.cache.mkdir(parents=True)
        self.inventory = self.root / "inventory.json"
        self.spec = ModelSpec(layers=1, experts=9, width=64, mid=64, top_k=8)
        self.gu, self.down, self.router = s._roles(0)
        self.arrays = {
            self.gu: np.full((9, 128, 64), 0x3F80, dtype="<u2"),
            self.down: np.full((9, 64, 64), 0x4000, dtype="<u2"),
            self.router: np.arange(576, dtype="<u2").reshape(9, 64),
        }
        for context in (
            patch.object(q, "SPEC", self.spec),
            patch.object(q.Qwen4Adapter, "spec", self.spec),
            patch.multiple(
                s,
                SHARDS=1,
                LAYERS=1,
                EXPERTS=9,
                WIDTH=64,
                MID=64,
                ROUTER_SHA256=sha256(self.arrays[self.router]).hexdigest(),
            ),
            patch.object(c, "TOKENS", 3),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.write(
            "config.json",
            {
                "model_type": "qwen4_moe",
                "text_config": {
                    "num_hidden_layers": 1,
                    "num_experts": 9,
                    "hidden_size": 64,
                    "moe_intermediate_size": 64,
                    "num_experts_per_tok": 8,
                    "dtype": "bfloat16",
                },
            },
        )
        name = "model-00001-of-00001.safetensors"
        header, payload = {}, b""
        for key, array in self.arrays.items():
            header[key] = dict(
                dtype="BF16",
                shape=list(array.shape),
                data_offsets=[len(payload), len(payload) + array.nbytes],
            )
            payload += array.tobytes()
        raw = json.dumps(header).encode()
        self.write(name, len(raw).to_bytes(8, "little") + raw + payload)
        self.write(
            s.INDEX,
            {"metadata": {"total_size": len(payload)}, "weight_map": {key: name for key in self.arrays}},
        )
        self.inv = s.verify_inventory(self.source, self.inventory)
        self.x = np.zeros((3, 64), "<u2")
        self.x[:, :2] = [[0x3F80, 0xC000], [0, 0x3F00], [0x4000, 0x4040]]
        self.ids = np.array([range(8), range(8), range(8)], "<u2")
        self.write_capture()

    def write(self, name, value):
        if isinstance(value, dict):
            value = json.dumps(value).encode()
            etag = sha1(f"blob {len(value)}\0".encode() + value).hexdigest()
        else:
            etag = sha256(value).hexdigest()
        (self.source / name).write_bytes(value)
        (self.cache / (name + ".metadata")).write_text(f"{s.REVISION}\n{etag}\n1.0\n")

    def write_capture(self, **updates):
        self.x.tofile(self.capture / "layer-00.bf16")
        self.ids.tofile(self.capture / "layer-00.ids")
        record = dict(
            layer=0,
            tokens=3,
            revision=s.REVISION,
            index_sha256=self.inv["index_sha256"],
            fit_sha256=c.FIT_SHA256,
            ids_sha256=sha256(self.ids).hexdigest(),
            inputs_sha256=sha256(self.x).hexdigest(),
            teacher="BF16 teacher",
            parent_residual=None,
            residual_sha256="f" * 64,
        )
        record.update(updates)
        (self.capture / "layer-00.json").write_text(json.dumps(record))

    def adapter(self, captures=True):
        return q.Qwen4Adapter(self.source, self.inventory, self.capture if captures else None)

    def test_real_weights_order_routes_and_empty_expert(self):
        adapter = self.adapter()
        self.assertEqual(q.inspect_model(self.source), self.spec)
        gate, up, down = adapter.weights(ExpertSpec(layer=0, expert=2))
        for array, expected in ((gate, 1), (up, 1), (down, 2)):
            self.assertEqual(array.dtype, np.float32)
            self.assertEqual(array.shape, (64, 64))
            np.testing.assert_array_equal(array, np.full((64, 64), expected))
        np.testing.assert_array_equal(
            adapter.activations(ExpertSpec(layer=0, expert=0))[:, :2], [[1, -2], [0, 0.5], [2, 3]]
        )
        self.assertEqual(adapter.activations(ExpertSpec(layer=0, expert=8)).shape, (0, 64))
        np.testing.assert_array_equal(adapter.counts(0), [3] * 8 + [0])
        counts = adapter.counts(0)
        counts[0] = 100
        self.assertEqual(adapter.counts(0)[0], 3)

    def test_identity_reproducibility_and_capture_binding(self):
        first = self.adapter().identity
        self.assertEqual(first, self.adapter().identity)
        self.assertNotEqual(first, self.adapter(captures=False).identity)
        self.x[0, 0] = 0x4000
        self.write_capture()
        self.assertNotEqual(first, self.adapter().identity)
        before = self.adapter()
        before.identity
        receipt = self.capture / "layer-00.json"
        receipt.write_text(receipt.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed"):
            before.identity
        with self.assertRaisesRegex(ValueError, "changed"):
            before.activations(ExpertSpec(layer=0, expert=0))

    def test_invalid_key_missing_captures_and_tampered_payload(self):
        adapter = self.adapter(captures=False)
        with self.assertRaisesRegex(ValueError, "captures"):
            adapter.activations(ExpertSpec(layer=0, expert=0))
        with self.assertRaises(ValueError):
            adapter.weights(ExpertSpec(layer=0, expert=9))
        self.x[0, 0] = 0x4000
        self.x.tofile(self.capture / "layer-00.bf16")
        with self.assertRaisesRegex(ValueError, "inputs_sha256"):
            self.adapter().identity

    def test_receipt_provenance_and_router_integrity(self):
        self.write_capture(fit_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "fit_sha256"):
            self.adapter().counts(0)
        (self.source / "model-00001-of-00001.safetensors").write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.adapter()

    def test_config_discovery_rejects_non_qwen_and_wrong_geometry(self):
        (self.source / "config.json").write_text('{"model_type":"other"}')
        with self.assertRaisesRegex(ValueError, "Qwen4"):
            q.inspect_model(self.source)
        (self.source / "config.json").write_text(
            json.dumps({"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 10}})
        )
        with self.assertRaisesRegex(ValueError, "geometry"):
            q.inspect_model(self.source)


if __name__ == "__main__":
    unittest.main()
