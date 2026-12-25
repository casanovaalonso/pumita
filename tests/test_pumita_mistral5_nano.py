"""CPU fixtures for Mistral's native two-projection MXFP4 expert layout."""

import json
import os
import shutil
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pumita.adapters import mistral5_nano as m
from pumita.adapters.mistral5_nano import _release as r
from pumita.core import ExpertSpec, ModelSpec


class Mxfp4Tests(unittest.TestCase):
    def test_all_nibbles_low_even_and_per_32_scale_without_division(self):
        codes = np.tile(np.arange(16, dtype="u1"), 4).reshape(1, 64)
        packed = codes[:, ::2] | (codes[:, 1::2] << 4)
        scales = np.array([[127, 128]], dtype="u1")
        actual = m.dequantize_mxfp4(packed, scales)
        table = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype="f")
        expected = np.tile(table, 4).reshape(1, 64)
        expected[:, 32:] *= 2
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(np.signbit(actual), np.signbit(expected))
        self.assertEqual(actual.dtype, np.float32)
        self.assertEqual(actual[0, 7], 6.0)
        self.assertEqual(actual[0, 39], 12.0)

    def test_scale_zero_is_small_power_not_zero_and_nan_scale_rejected(self):
        packed = np.full((1, 16), 0x11, dtype="u1")
        tiny = m.dequantize_mxfp4(packed, np.array([[0]], "u1"))
        np.testing.assert_array_equal(tiny, np.full((1, 32), np.float32(2.0**-128)))
        with self.assertRaisesRegex(ValueError, "NaN"):
            m.dequantize_mxfp4(packed, np.array([[255]], "u1"))
        with self.assertRaisesRegex(ValueError, "finite"):
            m.dequantize_mxfp4(np.full((1, 16), 0x77, "u1"), np.array([[254]], "u1"))

    def test_bad_shape_and_type_are_rejected(self):
        for packed, scales in (
            (np.zeros((1, 15), "u1"), np.zeros((1, 1), "u1")),
            (np.zeros((1, 16), "i1"), np.zeros((1, 1), "u1")),
            (np.zeros((1, 16), "u1"), np.zeros((1, 2), "u1")),
        ):
            with self.assertRaisesRegex(ValueError, "geometry"):
                m.dequantize_mxfp4(packed, scales)

    def test_observed_official_spec_is_latent_up_down_and_28_routed_layers(self):
        self.assertEqual(m.SPEC.roles, ("up", "down"))
        self.assertEqual(
            (m.SPEC.layers, m.SPEC.experts, m.SPEC.width, m.SPEC.mid, m.SPEC.top_k), (28, 512, 768, 4096, 10)
        )
        self.assertEqual(len(r.PHYSICAL_LAYER_IDS), 28)
        self.assertEqual((r.PHYSICAL_LAYER_IDS[0], r.PHYSICAL_LAYER_IDS[-1]), (5, 66))


class NativeAdapterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source"
        self.source.mkdir()
        self.dataset = self.root / "dataset"
        self.spec = ModelSpec(layers=2, experts=3, width=64, mid=64, top_k=2, roles=("up", "down"))
        for context in (
            patch.object(m, "SPEC", self.spec),
            patch.object(m.Mistral5NanoAdapter, "spec", self.spec),
            patch.object(r, "PHYSICAL_LAYER_IDS", (5, 7)),
        ):
            context.start()
            self.addCleanup(context.stop)
        config = dict(
            dim=r.HIDDEN_WIDTH,
            n_layers=r.SUBLAYERS,
            ffn_type="squared_relu",
            squared_relu_tanh_clamp_scale=r.CLAMP,
            moe=dict(
                num_experts=3,
                num_experts_per_tok=2,
                expert_hidden_dim=64,
                expert_latent_dim=64,
                experts_fake_quant="mxfp4",
                num_shared_experts=1,
            ),
            converted=dict(PackMxfp4RoutedExperts=True),
        )
        self.params = self.source / r.PARAMS
        self.params.write_text(json.dumps(config))
        header, payload = {}, bytearray()

        def append(key, shape, dtype, code=0):
            size = int(np.prod(shape)) * {"U8": 1, "BF16": 2}[dtype]
            start = len(payload)
            payload.extend(bytes([code]) * size)
            header[key] = dict(dtype=dtype, shape=list(shape), data_offsets=[start, len(payload)])

        for layer in (5, 7):
            for expert in range(3):
                prefix = f"layers.{layer}.experts.{expert}."
                for role, value in (("w1", 0x22), ("w2", 0xCC)):
                    append(prefix + role + ".weight", (64, 32), "U8", value)
                    append(prefix + role + ".weight_scale", (64, 2), "U8", 127)
            for key, shape in (
                ("gate.weight", (3, r.HIDDEN_WIDTH)),
                ("router_biases", (3,)),
                ("routed_expert_down_proj.weight", (64, r.HIDDEN_WIDTH)),
                ("routed_expert_norm.weight", (64,)),
                ("routed_expert_up_proj.weight", (r.HIDDEN_WIDTH, 64)),
            ):
                append(f"layers.{layer}.{key}", shape, "BF16")
        raw_header = json.dumps(header).encode()
        raw_shard = len(raw_header).to_bytes(8, "little") + raw_header + payload
        name = "consolidated-00001-of-00001.safetensors"
        self.shard = self.source / name
        self.shard.write_bytes(raw_shard)
        index = dict(metadata=dict(total_size=len(payload)), weight_map={key: name for key in header})
        self.index = self.source / r.INDEX
        self.index.write_text(json.dumps(index))
        for context in (
            patch.object(r, "PARAMS_SHA256", sha256(self.params.read_bytes()).hexdigest()),
            patch.object(r, "INDEX_SHA256", sha256(self.index.read_bytes()).hexdigest()),
            patch.object(r, "PAYLOAD_BYTES", len(payload)),
            patch.object(
                r,
                "SHARDS",
                {name: (len(raw_shard), sha256(raw_shard).hexdigest(), sha256(raw_header).hexdigest())},
            ),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.inputs = np.zeros((3, 64), "f")
        self.inputs[:, :2] = [[1, -2], [0, 0.5], [2, 3]]
        self.ids = np.array([[0, 1], [1, 0], [1, 0]], dtype="i4")
        self.teacher = dict(
            implementation="synthetic-test-teacher",
            revision="test-commit",
            dtype="bfloat16",
            corpus_sha256="f" * 64,
        )

    def capture(self):
        source_id = m.Mistral5NanoAdapter(self.source).source_identity
        return m.write_capture(
            self.dataset, 0, self.inputs, self.ids, source_identity=source_id, teacher=self.teacher
        )

    @unittest.skipUnless(os.environ.get("PUMITA_TEST_ENCODER_DIR"), "Set the HIP test environment")
    def test_native_adapter_to_verified_hip_archive(self):
        from pumita.adapters import reader
        from pumita.calibration import calibrate
        from pumita.core import QuantizationConfig
        from pumita.pipeline import quantize, verify_export
        from pumita.quantizers import HipQuantizer, decode_matrix

        adapter = reader(self.source)
        source_id = adapter.Mistral5NanoAdapter(self.source).source_identity
        for layer in range(self.spec.layers):
            adapter.write_capture(
                self.dataset, layer, self.inputs, self.ids, source_identity=source_id, teacher=self.teacher
            )
        model = adapter.open_adapter(self.source, self.dataset)
        stats = calibrate(model, self.root / "stats.json")
        out = self.root / "archive"
        table = Path(os.environ["PUMITA_TEST_TABLE"])
        with HipQuantizer(Path(os.environ["PUMITA_TEST_ENCODER_DIR"]), table) as encoder:
            quantize(model, stats, QuantizationConfig(), encoder, out, encoder_identity="test", batch_size=3)
        data = verify_export(out)
        self.assertEqual(len(data["experts"]), 6)
        for expert in data["experts"]:
            self.assertEqual(set(expert["matrices"]), {"up", "down"})
            for role, sign in (("up", 1), ("down", -1)):
                raw = (out / expert["matrices"][role]["path"]).read_bytes()
                w = decode_matrix(raw, 64, 64, "h64", table)
                self.assertTrue(np.isfinite(w).all())
                self.assertGreater(sign * w.mean(), 0)

    def test_metadata_only_inspection_and_true_two_matrix_reading(self):
        self.assertEqual(m.inspect_model(self.source), self.spec)
        adapter = m.Mistral5NanoAdapter(self.source)
        up, down = adapter.weights(ExpertSpec(0, 1))
        np.testing.assert_array_equal(up, np.ones((64, 64), dtype="f"))
        np.testing.assert_array_equal(down, np.full((64, 64), -2, dtype="f"))
        self.assertEqual((up.dtype, down.dtype), (np.float32, np.float32))
        self.assertEqual(adapter.physical_layer_ids, (5, 7))
        self.shard.unlink()
        self.assertEqual(m.inspect_model(self.source), self.spec)

    def test_capture_roundtrip_order_empty_expert_and_identity_path_independence(self):
        self.capture()
        adapter = m.open_adapter(self.source, self.dataset)
        self.assertEqual(adapter.counts(0), [3, 3, 0])
        np.testing.assert_array_equal(adapter.activations(ExpertSpec(0, 0)), self.inputs)
        self.assertEqual(adapter.activations(ExpertSpec(0, 2)).shape, (0, 64))
        original = adapter.identity
        copy = self.root / "copy"
        shutil.copytree(self.source, copy)
        copied = m.Mistral5NanoAdapter(copy, self.dataset)
        self.assertEqual(copied.identity, original)
        self.assertEqual(copied.source_identity, adapter.source_identity)
        with self.assertRaisesRegex(ValueError, "Missing"):
            adapter.counts(1)

    def test_source_full_hash_detects_payload_corruption_with_intact_headers(self):
        data = bytearray(self.shard.read_bytes())
        data[-1] ^= 1
        self.shard.write_bytes(data)
        adapter = m.Mistral5NanoAdapter(self.source)
        with self.assertRaisesRegex(ValueError, "SHA256"):
            adapter.weights(ExpertSpec(0, 0))

    def test_source_and_capture_changes_after_validation_fail(self):
        receipt = self.capture()
        adapter = m.Mistral5NanoAdapter(self.source, self.dataset)
        adapter.identity
        receipt.write_text(receipt.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "changed"):
            adapter.activations(ExpertSpec(0, 0))
        with self.assertRaisesRegex(ValueError, "changed"):
            adapter.identity
        self.params.write_text(self.params.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "source changed"):
            adapter.source_identity

    def test_helper_refuses_bad_real_capture_contract_and_overwrites(self):
        source_id = m.Mistral5NanoAdapter(self.source).source_identity
        for updates in (
            dict(expert_ids=np.array([[0, 0], [1, 0], [1, 0]], "i4")),
            dict(inputs=np.zeros((3, 3072), "f")),
            dict(teacher={}),
            dict(source_identity="unverified"),
        ):
            args = dict(
                inputs=self.inputs, expert_ids=self.ids, source_identity=source_id, teacher=self.teacher
            )
            args.update(updates)
            with self.assertRaises(ValueError):
                m.write_capture(self.dataset, 0, **args)
        self.capture()
        with self.assertRaises(FileExistsError):
            self.capture()

    def test_factory_rejects_inventory_missing_dataset_and_invalid_key(self):
        with self.assertRaisesRegex(ValueError, "inventory"):
            m.open_adapter(self.source, self.dataset, inventory="other")
        with self.assertRaisesRegex(ValueError, "dataset"):
            m.open_adapter(self.source)
        adapter = m.Mistral5NanoAdapter(self.source)
        with self.assertRaises(ValueError):
            adapter.weights(ExpertSpec(2, 0))
        with self.assertRaisesRegex(ValueError, "captures"):
            adapter.counts(0)

    def test_cannot_mix_calibration_corpora(self):
        self.capture()
        adapter = m.Mistral5NanoAdapter(self.source)
        m.write_capture(
            self.dataset,
            1,
            self.inputs,
            self.ids,
            source_identity=adapter.source_identity,
            teacher={**self.teacher, "corpus_sha256": "0" * 64},
        )
        with self.assertRaisesRegex(ValueError, "across layers"):
            _ = m.open_adapter(self.source, self.dataset).identity

    def test_receipt_requires_verified_source_and_input_boundary(self):
        receipt = self.capture()
        record = json.loads(receipt.read_text())
        record["input_boundary"] = "router.hidden3072"
        receipt.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, "input_boundary"):
            m.Mistral5NanoAdapter(self.source, self.dataset).identity

    def test_adapter_owned_clamped_relu2_moments_and_empty_identity(self):
        adapter = m.Mistral5NanoAdapter(self.source)
        up, down = np.eye(64, dtype="f"), np.zeros((64, 64), dtype="f")
        inputs = np.zeros((2, 64), dtype="f")
        inputs[:, :2] = [[1, -2], [40, 0]]
        g, h = adapter.moments(inputs, (up, down))
        self.assertEqual((g.dtype, h.dtype), (np.float32, np.float32))
        self.assertEqual(g[0, 0], 1601)
        self.assertEqual(g[0, 1], -2)
        expected = (16 * np.tanh(1 / 16)) ** 4 + (16 * np.tanh(40 / 16)) ** 4
        self.assertAlmostEqual(float(h[0, 0]) / expected, 1.0, places=6)
        self.assertEqual(h[1, 1], 0)
        self.assertLess(h[0, 0], 16**4 + 1)
        first, second = adapter.moments(np.empty((0, 64), "f"), (up, down))
        np.testing.assert_array_equal(first, np.eye(64, dtype="f"))
        np.testing.assert_array_equal(second, np.eye(64, dtype="f"))
        with self.assertRaises(ValueError):
            adapter.moments(inputs.astype("d"), (up, down))


if __name__ == "__main__":
    unittest.main()
