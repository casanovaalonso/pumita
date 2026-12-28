"""Tiny CPU-only examples using the real Qwen4 and Mistral Nano adapters."""

import unittest

import numpy as np
import test_pumita_mistral5_nano as nano_fixture
import test_pumita_qwen4 as qwen_fixture

from pumita.adapters import mistral5_nano, qwen4
from pumita.calibration import calibrate, load_stats
from pumita.core import ExpertSpec, QuantizationConfig
from pumita.pipeline import quantize, verify_export
from pumita.policies import plan_precision


class DeterministicCPUEncoder:
    """Test double emitting valid-sized blocks, not a numerical quantizer."""

    table_sha256 = "a" * 64

    def __init__(self):
        self.calls = 0
        self.interrupt_at = 4

    def encode(self, weights, gram, count, codec):
        self.calls += 1
        if self.calls == self.interrupt_at:
            raise OSError("simulated interruption")
        self.assert_compatible(weights, gram, count)
        return (b"\x00\x3c" + bytes(16 if codec == "h64" else 32)) * (weights.size // 64)

    @staticmethod
    def assert_compatible(weights, gram, count):
        if gram.shape != (weights.shape[1], weights.shape[1]) or count < 0:
            raise ValueError("Invalid test encoder input")


class AdapterExampleTests(unittest.TestCase):
    def fixture(self, cls):
        fixture = cls()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        return fixture

    def exercise_pipeline(self, adapter, root, roles, expert_count):
        stats_path = root / "example-calibration.json"
        stats = calibrate(adapter, stats_path)
        self.assertEqual(load_stats(stats_path), stats)
        config = QuantizationConfig("uniform", 2.25)
        plan = plan_precision(adapter.spec, stats.counts, config)
        self.assertGreater(plan.payload_bytes, 0)
        encoder = DeterministicCPUEncoder()
        out = root / "example-export"

        def encode():
            return quantize(adapter, stats, config, encoder, out, encoder_identity="synthetic-cpu-example-v1")

        with self.assertRaisesRegex(OSError, "simulated interruption"):
            encode()
        self.assertFalse((out / "manifest.json").exists())
        encode()
        calls = encoder.calls
        data = verify_export(out)
        self.assertEqual(data["usage"], "experimental")
        self.assertEqual(len(data["experts"]), expert_count)
        self.assertEqual(set(data["experts"][0]["matrices"]), set(roles))
        self.assertEqual(data["precision"]["payload_bytes"], plan.payload_bytes)
        encode()
        self.assertEqual(encoder.calls, calls)
        self.assertEqual(verify_export(out), data)

    def test_qwen4_bf16_fixture(self):
        fixture = self.fixture(qwen_fixture.Qwen4AdapterTests)
        self.assertEqual(qwen4.inspect_model(fixture.source), fixture.spec)
        adapter = qwen4.open_adapter(fixture.source, fixture.capture, fixture.inventory)
        gate, up, down = adapter.weights(ExpertSpec(0, 0))
        np.testing.assert_array_equal(gate, np.ones((64, 64), "f"))
        np.testing.assert_array_equal(up, gate)
        np.testing.assert_array_equal(down, np.full((64, 64), 2, "f"))
        self.assertEqual(adapter.counts(0), [3] * 8 + [0])
        self.exercise_pipeline(adapter, fixture.root, ("gate", "up", "down"), 9)

    def test_mistral_nano_mxfp4_fixture(self):
        fixture = self.fixture(nano_fixture.NativeAdapterTests)
        source_id = mistral5_nano.Mistral5NanoAdapter(fixture.source).source_identity
        for layer in range(fixture.spec.layers):
            mistral5_nano.write_capture(
                fixture.dataset,
                layer,
                fixture.inputs,
                fixture.ids,
                source_identity=source_id,
                teacher=fixture.teacher,
            )
        self.assertEqual(mistral5_nano.inspect_model(fixture.source), fixture.spec)
        adapter = mistral5_nano.open_adapter(fixture.source, fixture.dataset)
        up, down = adapter.weights(ExpertSpec(0, 0))
        np.testing.assert_array_equal(up, np.ones((64, 64), "f"))
        np.testing.assert_array_equal(down, np.full((64, 64), -2, "f"))
        self.assertEqual(adapter.counts(0), [3, 3, 0])
        self.exercise_pipeline(adapter, fixture.root, ("up", "down"), 6)


if __name__ == "__main__":
    unittest.main()
