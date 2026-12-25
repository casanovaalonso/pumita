"""CPU codec checks; HIP smoke runs only with PUMITA_TEST_ENCODER_DIR set."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pumita.quantizers import HipQuantizer, decode_matrix, matrix_bytes
from pumita.quantizers._reference import pack_q4_reference


class CodecTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.table = Path(self.tmp.name) / "levels.f32le"
        self.levels = np.random.default_rng(42).normal(size=4096).astype("<f4")
        self.table.write_bytes(self.levels.tobytes())

    def test_import_has_no_model_or_gpu_dependency(self):
        code = """
import sys
sys.path.insert(0, sys.argv[1])
class Block:
    def find_spec(self, name, *args):
        if name.startswith(('qwen', 'hip_encoder', 'torch', 'gguf', 'caldera')):
            raise AssertionError(name)
sys.meta_path.insert(0, Block())
from pumita.quantizers import HipQuantizer, decode_matrix, matrix_bytes
with HipQuantizer('missing-dlls', 'missing-table'):
    assert matrix_bytes(2, 128, 'h64') == 72
"""
        subprocess.run([sys.executable, "-IB", "-c", code, str(ROOT / "src")], cwd=self.tmp.name, check=True)

    def test_byte_geometry(self):
        self.assertEqual(matrix_bytes(3, 128, "h64"), 108)
        self.assertEqual(matrix_bytes(3, 128, "q4"), 204)
        for dims in ((0, 64), (1, 63), (True, 64), (1, 64.0)):
            with self.assertRaises(ValueError):
                matrix_bytes(*dims, "h64")
        with self.assertRaises(ValueError):
            matrix_bytes(1, 64, "other")

    def test_circular_and_basis_match_existing_reader(self):
        sys.path.insert(0, str(ROOT / "experiments/trellis_hip"))
        from qwen_bf16_expert_error import decode as old_decode

        rng = np.random.default_rng(17)
        rows, cols = 7, 192
        packed = rng.integers(0, 256, (rows * cols // 64, 18), dtype="u1")
        packed[:, :2] = np.full((len(packed), 1), 0.75, "<f2").view("u1")
        actual = decode_matrix(packed.tobytes(), rows, cols, "h64", self.table)
        expected = old_decode(packed, (rows, cols), self.levels)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.dtype("f"))

    def test_raw_q4_matches_existing_oracle_without_header(self):
        weights = np.random.default_rng(91).normal(size=(3, 128)).astype("f")
        weights[0, :64] = 0
        weights[1, :64] = np.resize([-8.0, -3.5, -2.5, 0.0, 0.5, 1.5, 7.0], 64)
        blocks = pack_q4_reference(weights)
        actual = decode_matrix(blocks.tobytes(), 3, 128, "q4", Path("unused"))
        scales = blocks[:, :2].copy().view("<f2").astype("f")
        expected = np.empty((len(blocks), 64), "f")
        expected[:, ::2] = ((blocks[:, 2:] & 15).astype("i") - 8) * scales
        expected[:, 1::2] = ((blocks[:, 2:] >> 4).astype("i") - 8) * scales
        np.testing.assert_array_equal(actual, expected.reshape(3, 128))
        self.assertEqual(len(blocks.tobytes()), matrix_bytes(3, 128, "q4"))
        self.assertLessEqual(float(np.max(abs(actual - weights))), 0.5)

    def test_reject_bad_payloads_and_tables(self):
        for codec, size in (("h64", 18), ("q4", 34)):
            for bad in (b"", bytes(size - 1), bytes(size + 1), bytes(size)):
                with self.assertRaises(ValueError):
                    decode_matrix(bad, 1, 64, codec, self.table)
            data = bytearray(size)
            data[:2] = np.array([-1], "<f2").tobytes()
            with self.assertRaises(ValueError):
                decode_matrix(bytes(data), 1, 64, codec, self.table)
        data = np.zeros(18, "u1")
        data[:2] = np.array([1], "<f2").view("u1")
        for table_data in (b"bad", np.full(4096, np.nan, "<f4").tobytes()):
            self.table.write_bytes(table_data)
            with self.assertRaises(ValueError):
                decode_matrix(data.tobytes(), 1, 64, "h64", self.table)

    def test_unnormalized_moments_and_zero_count_identity(self):
        from pumita.quantizers import _quantizer

        calls = []

        class FakeEncoder:
            def __init__(self, path, width, max_rows, table, *, circular, batch_size):
                self.batch_size = batch_size
                self.assertions = (path.name, width, max_rows, circular)
                calls.append(self)

            def prepare_moments(self, raw, counts, *, adaptive):
                self.prepared = (raw.copy(), counts.copy(), adaptive)

            def encode_batch(self, w):
                return np.full((self.batch_size, w.shape[1], w.shape[2] // 64 * 18), 19, "u1")

            def close(self):
                self.closed = True

        w = np.ones((2, 128), "f")
        gram = np.eye(128, dtype="f") * 17
        with patch.object(_quantizer, "HipEncoder", FakeEncoder):
            with HipQuantizer(Path(self.tmp.name), self.table) as quant:
                data = quant.encode(w, gram, 17, "h64")
                self.assertEqual(len(data), matrix_bytes(2, 128, "h64"))
                self.assertEqual(calls[0].assertions, ("trellis_tiled.dll", 128, 2, True))
                raw, counts, adaptive = calls[0].prepared
                np.testing.assert_array_equal(raw[0], gram)
                np.testing.assert_array_equal(counts, [17])
                self.assertTrue(adaptive)
                quant.encode(w, gram, 0, "h64")
                np.testing.assert_array_equal(calls[0].prepared[0][0], np.eye(128))
                np.testing.assert_array_equal(calls[0].prepared[1], [1])
                self.assertEqual(len(calls), 1)
                packed = quant.encode_h64_batch(np.stack([w, w]), np.stack([gram, gram]), [0, 17])
                self.assertEqual(packed.shape, (2, 2, 36))
                np.testing.assert_array_equal(calls[1].prepared[0][0], np.eye(128))
                np.testing.assert_array_equal(calls[1].prepared[0][1], gram)
                np.testing.assert_array_equal(calls[1].prepared[1], [1, 17])
                self.assertTrue(calls[0].closed)
            self.assertTrue(calls[1].closed)
            with self.assertRaisesRegex(RuntimeError, "Closed"):
                quant.encode(w, gram, 1, "h64")

    def test_q4_facade_streams_raw_blocks(self):
        w = np.random.default_rng(1).normal(size=(16385, 64)).astype("f")
        with HipQuantizer(Path(self.tmp.name), self.table) as quant:
            quant._q4 = pack_q4_reference
            data = quant.encode(w, np.eye(64), 0, "q4")
        self.assertEqual(data, pack_q4_reference(w).tobytes())

    def test_invalid_inputs_fail_before_loading_hip(self):
        w, gram = np.ones((1, 64), "f"), np.eye(64)
        with HipQuantizer(Path(self.tmp.name), self.table) as quant:
            for count in (-1, 2**32, True, 1.5):
                with self.assertRaises(ValueError):
                    quant.encode(w, gram, count, "h64")
            with self.assertRaises(ValueError):
                quant.encode(w * np.nan, gram, 1, "q4")
            with self.assertRaises(ValueError):
                quant.encode(w, gram[:2], 1, "h64")


@unittest.skipUnless(
    os.environ.get("PUMITA_TEST_ENCODER_DIR"), "Set PUMITA_TEST_ENCODER_DIR and PUMITA_TEST_TABLE to run HIP"
)
class HipSmokeTests(unittest.TestCase):
    def test_small_roundtrip_and_repeatability(self):
        directory = Path(os.environ["PUMITA_TEST_ENCODER_DIR"])
        table = Path(os.environ["PUMITA_TEST_TABLE"])
        rng = np.random.default_rng(1907)
        weights = rng.normal(size=(4, 128)).astype("f") * 0.1
        x = rng.normal(size=(31, 128)).astype("f")
        with HipQuantizer(directory, table) as quant:
            for codec in ("h64", "q4"):
                data = quant.encode(weights, x.T @ x, len(x), codec)
                self.assertEqual(len(data), matrix_bytes(4, 128, codec))
                self.assertEqual(data, quant.encode(weights, x.T @ x, len(x), codec))
                decoded = decode_matrix(data, 4, 128, codec, table)
                self.assertTrue(np.isfinite(decoded).all())
                self.assertLess(np.linalg.norm(decoded - weights) / np.linalg.norm(weights), 1.0)
                if codec == "q4":
                    self.assertEqual(data, pack_q4_reference(weights).tobytes())
            unseen = quant.encode(weights, np.zeros((128, 128), "f"), 0, "h64")
            identity = quant.encode(weights, np.eye(128, dtype="f"), 1, "h64")
            self.assertEqual(unseen, identity)


if __name__ == "__main__":
    unittest.main()
