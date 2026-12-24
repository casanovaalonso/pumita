"""Offline CPU checks. Set QWEN_Q4K_DLL to exercise a local ggml-base build."""
import ctypes as ct
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_q4k as q


def weights():
    # Distinct signed values at the beginning and end of all six matrices.
    gu = np.zeros((2, 1024, 2048), "<u2")
    down = np.zeros((2, 2048, 512), "<u2")
    for i, matrices in enumerate((gu[:, :512], gu[:, 512:], down)):
        for j, matrix in enumerate(matrices):
            x = np.float32(i + 3*j + 1)
            matrix[0, :256:2] = int(x.view("u4")) >> 16
            matrix[-1, -256::2] = int((-x).view("u4")) >> 16
    return gu, down, None


def marker_chunk(kind, src, dst, start, rows, cols, imatrix):
    # Stand in for only the native library. Preserve the two edge values
    # and row width in the output so incorrect BF16 conversion/layout shows.
    if kind != 12 or start != 0 or imatrix is not None:
        raise ValueError("unexpected GGML parameters")
    floats = (ct.c_float * (rows * cols)).from_address(src)
    size = rows * cols // 256 * 144
    ct.memset(dst, 0, size)
    struct.pack_into("<ffI", (ct.c_char * size).from_address(dst), 0,
                     floats[0], floats[-2], cols)
    return size


class Q4KTests(unittest.TestCase):
    def setUp(self):
        self.lib = Mock()
        self.lib.ggml_type_name.return_value = b"q4_K"
        self.lib.ggml_blck_size.return_value = 256
        self.lib.ggml_type_size.return_value = 144
        self.lib.ggml_quantize_requires_imatrix.return_value = False
        self.lib.ggml_quantize_chunk.side_effect = marker_chunk

    def encoder(self):
        with patch.object(ct, "CDLL", return_value=self.lib):
            return q.Q4K(Path("ggml-base.dll"))

    def test_incompatible_ggml(self):
        for name, value in (("ggml_type_name", b"q5_K"), ("ggml_blck_size", 32),
                            ("ggml_type_size", 128), ("ggml_quantize_requires_imatrix", True)):
            with self.subTest(name=name), patch.object(self.lib, name, return_value=value):
                with self.assertRaises(ValueError):
                    self.encoder()

    def test_unverified_inventory_rejected(self):
        with self.assertRaisesRegex(ValueError, "inventory"):
            next(self.encoder().chunks(Path("."), {}, 0))

    def test_streams_in_expert_then_gate_up_down_order(self):
        gu, down, _ = weights()
        down[1, 0, 0] = 0x7f80
        with patch.object(q.shards, "EXPERTS", 2), patch.object(
                q.shards, "layer_weights", return_value=(gu, down, None)):
            chunks = self.encoder().chunks(Path("."), {}, 0)
            first = next(chunks)
            self.assertIsInstance(first, bytes)
            self.assertEqual(len(first), 1_769_472)
            self.assertEqual([struct.unpack_from("<ffI", first, pos)
                              for pos in (0, 589824, 1179648)],
                             [(1, -1, 2048), (2, -2, 2048), (3, -3, 512)])
            with self.assertRaisesRegex(ValueError, "finite"):
                next(chunks)

    def test_rejects_bad_shape_before_native_write(self):
        gu, down, _ = weights()
        with patch.object(q.shards, "EXPERTS", 2), patch.object(
                q.shards, "layer_weights", return_value=(gu, down[:, :, :-1], None)):
            with self.assertRaises(ValueError):
                next(self.encoder().chunks(Path("."), {}, 0))

    def test_short_write_never_yields_a_chunk(self):
        self.lib.ggml_quantize_chunk.side_effect = None
        self.lib.ggml_quantize_chunk.return_value = 589823
        with patch.object(q.shards, "EXPERTS", 2), patch.object(
                q.shards, "layer_weights", return_value=weights()):
            with self.assertRaises(RuntimeError):
                next(self.encoder().chunks(Path("."), {}, 0))

    def test_decode_requires_one_complete_expert(self):
        encoder = self.encoder()
        for size in (0, 1_769_471, 1_769_473):
            with self.assertRaises(ValueError):
                encoder.dequantize(bytes(size))

    def test_single_expert_requires_bf16_and_correct_shape(self):
        encoder = self.encoder()
        gu, down, _ = weights()
        with self.assertRaises(ValueError):
            encoder.encode_expert(gu[0].astype("f"), down[0])
        with self.assertRaises(ValueError):
            encoder.encode_expert(gu[0], down[0].T)

    @unittest.skipUnless(os.environ.get("QWEN_Q4K_DLL"), "optional local ggml-base")
    def test_ggml_rejects_nonfinite_block(self):
        encoder = q.Q4K(Path(os.environ["QWEN_Q4K_DLL"]))
        raw = bytes(1_769_472 - 144) + struct.pack("<e", float("nan")) + bytes(142)
        with self.assertRaisesRegex(ValueError, "finite"):
            encoder.dequantize(raw)

    @unittest.skipUnless(os.environ.get("QWEN_Q4K_DLL"), "optional local ggml-base")
    def test_ggml_decode_first_and_last_blocks(self):
        encoder = q.Q4K(Path(os.environ["QWEN_Q4K_DLL"]))
        gu, down, _ = weights()
        with patch.object(q.shards, "EXPERTS", 2), patch.object(
                q.shards, "layer_weights", return_value=(gu, down, None)):
            chunks = list(encoder.chunks(Path("."), {}, 0))
        self.assertEqual(len(chunks), 2)
        for expert, raw in enumerate(chunks):
            self.assertEqual(len(raw), 1_769_472)
            self.assertEqual(encoder.encode_expert(gu[expert], down[expert]), raw)
            decoded = encoder.dequantize(raw)
            self.assertIsInstance(decoded, tuple)
            self.assertEqual([a.shape for a in decoded], [(512, 2048), (512, 2048), (2048, 512)])
            for part in range(3):
                self.assertEqual(decoded[part].dtype, np.float32)
                for offset, sign in ((0, 1), (589824 - 144, -1)):
                    pos = part * 589824 + offset
                    d, dmin = struct.unpack_from("<ee", raw, pos)
                    scale, minimum = raw[pos + 4] & 63, raw[pos + 8] & 63
                    for j in (0, 1):
                        value = d * scale * (raw[pos + 16 + j] & 15) - dmin * minimum
                        expected = sign * (expert * 3 + part + 1) if j == 0 else 0
                        self.assertAlmostEqual(value, expected, delta=0.01)
                        index = (0 if sign == 1 else -256) + j
                        self.assertEqual(decoded[part].flat[index], value)
