import sys
import tracemalloc
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from quant_amd.gguf_encoder import (
    _decode_blocks, _feedback_table, _rotate, encode, encode_resident, prepare_gram,
)


def rotation(cols):
    groups = cols // 64
    basis = np.zeros((cols, cols))
    for k in range(cols):
        j = k + 1
        sign = -1 if ((j * 2654435761) ^ (j * j * 2246822519)) & (1 << 31) else 1
        group, lane = k % groups, k // groups
        basis[k, group * 64:(group + 1) * 64] = [
            sign * (-1) ** ((lane & out).bit_count()) / 8 for out in range(64)
        ]
    return basis


class Device:
    """CPU stand-in for Vulkan transfers and a fixed-path beam result."""

    def __init__(self):
        self.up = memoryview(bytearray(1 << 20))
        self.arena = bytearray(1 << 20)
        self.targets = []
        self.diagonals = []

    def send(self, offset, length):
        self.arena[4 * offset:4 * offset + length] = self.up[:length]

    def read(self, offset, count, dtype):
        return np.frombuffer(self.arena, dtype=dtype, count=count, offset=4 * offset)

    def run(self, shader, x, y, *args):
        if shader == "engine_h64":
            src, dst, cols = args
            assert x == cols // 64
            self.read(dst, y * cols, "<f4")[:] = (
                self.read(src, y * cols, "<f4").reshape(y, cols) @ rotation(cols)
            ).ravel()
            return

        assert shader == "trellis_encode"
        src, dst, lut, groups, diagonal = args
        assert x == (groups + 63) // 64 and y == 1 and lut == 0
        target = self.read(src, groups * 64, "<f4").reshape(groups, 64).copy()
        self.targets.append(target)
        if diagonal:
            self.diagonals.append(self.read(diagonal, 64, "<f4").copy())
        words = self.read(dst, 5 * groups, "<u4").reshape(groups, 5)
        words[:, 0] = (target != 0).any(axis=1) * 0x3c00
        words[:, 1:] = 0xe4e4e4e4


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(42)
        self.table = self.rng.normal(size=4096).astype("f4")

    def test_plain_layout_and_positive_zero_scale(self):
        weights = self.rng.normal(size=(5, 192)).astype("f4")[::2]
        weights[0] = 0
        original = weights.copy()
        device = Device()
        packed = encode(device, weights, self.table)
        self.assertEqual(packed.shape, (3, 54))
        self.assertEqual(packed.dtype, np.uint8)
        self.assertTrue(packed.flags.c_contiguous)
        np.testing.assert_array_equal(weights, original)
        np.testing.assert_allclose(device.targets[0], (weights @ rotation(192)).reshape(-1, 64),
                                   atol=1e-6)
        np.testing.assert_array_equal(device.read(0, 4096, "<f4"), self.table)
        blocks = packed.reshape(3, 3, 18)
        np.testing.assert_array_equal(blocks[0, :, 0], 1)
        np.testing.assert_array_equal(blocks[1:, :, 1], 0x3c)
        np.testing.assert_array_equal(blocks[:, :, 2:], 0xe4)

    def test_ldlq_original_basis_and_right_to_left_feedback(self):
        cols = 192
        weights = self.rng.normal(size=(4, cols)).astype("f4")
        features = self.rng.normal(size=(200, cols))
        gram = features.T @ features / len(features)
        original = gram.copy()
        device = Device()
        with patch("quant_amd.gguf_encoder._PANEL_COLUMNS", 128):
            packed = encode(device, weights, self.table, gram)
        np.testing.assert_array_equal(gram, original)
        factor = prepare_gram(gram)
        np.testing.assert_array_equal(encode(Device(), weights, self.table, factor), packed)

        basis = rotation(cols)
        transformed = basis.T @ gram @ basis
        lower = np.linalg.cholesky(transformed + np.eye(cols) * np.mean(np.diag(gram)) * .05)
        rotated = weights @ basis
        error = np.empty_like(rotated)
        state = 0
        levels = []
        for i in range(64):
            state = (state * 4 + i % 4) % 4096
            levels.append(self.table[state])
        for i, lo in enumerate((128, 64, 0)):
            hi = lo + 64
            block = lower[lo:hi, lo:hi]
            expected = rotated[:, lo:hi] + error[:, hi:] @ lower[hi:, lo:hi] @ np.linalg.inv(block)
            np.testing.assert_allclose(device.targets[i], expected, atol=1e-6)
            diagonal = (block ** 2).sum(axis=1)
            np.testing.assert_allclose(device.diagonals[i], diagonal / diagonal.mean(), atol=1e-6)
            error[:, lo:hi] = rotated[:, lo:hi] - levels

    def test_rotation_exact_for_strided_and_partial_tiles(self):
        for dtype in ("f4", "f8"):
            rows = self.rng.normal(size=(576, 599)).astype(dtype).T
            original = rows.copy()
            i = np.arange(1, 577, dtype=np.uint32)
            sign = ((i * 2654435761) ^ (i * i * 2246822519)) >> 31
            expected = (rows * (1 - 2*sign.astype(np.int8))).reshape(-1, 64, 9)
            expected = expected.transpose(0, 2, 1).copy()
            for width in (1, 2, 4, 8, 16, 32):
                pair = expected.reshape(-1, 2, width)
                left = pair[:, 0].copy()
                pair[:, 0] = left + pair[:, 1]
                pair[:, 1] = left - pair[:, 1]
            got = _rotate(rows)
            self.assertEqual(got.dtype, rows.dtype)
            self.assertEqual(got.tobytes(), (expected * 0.125).tobytes())
            np.testing.assert_array_equal(rows, original)

    def test_rotation_bounds_temporary_storage(self):
        rows = np.ones((1024, 1024), dtype="f8")
        if tracemalloc.is_tracing():
            self.skipTest('An existing tracing session owns the peak counter')
        tracemalloc.start()
        try:
            result = _rotate(rows)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        self.assertLess(peak, result.nbytes + 2 * 1024**2)


    def test_packed_feedback_matches_scalar_state_machine(self):
        packed = self.rng.integers(0, 256, size=(65, 18), dtype="u1")
        scales = self.rng.uniform(0.01, 2, size=65).astype("<f2")
        packed[:, :2] = scales.view("u1").reshape(-1, 2)
        expected = np.empty((len(packed), 64), dtype="f4")
        for i, block in enumerate(packed):
            state = 0
            for j in range(64):
                symbol = (int(block[2 + j//4]) >> (2*(j%4))) & 3
                state = (4*state + symbol) & 4095
                expected[i, j] = self.table[state] * np.float32(scales[i])
        before = packed.copy()
        np.testing.assert_array_equal(_decode_blocks(packed, _feedback_table(self.table)), expected)
        np.testing.assert_array_equal(packed, before)


    def test_resident_rejects_bad_layout_before_upload(self):
        factor = prepare_gram(np.eye(64))
        with self.assertRaisesRegex(ValueError, "exceeds"):
            encode_resident(None, np.broadcast_to(np.float32(0), (1, 4096)),
                            self.table, factor)
        with self.assertRaisesRegex(ValueError, "resident input"):
            encode_resident(None, np.zeros((1, 128), "f4"), self.table, factor)
        with self.assertRaisesRegex(ValueError, "resident input"):
            encode_resident(None, np.full((1, 64), np.nan, "f4"), self.table, factor)

    def test_gram_symmetry_preserves_tolerance_and_finite_checks(self):
        x = self.rng.normal(size=(300, 320))
        gram = x.T @ x
        with patch("numpy.allclose", side_effect=AssertionError("full comparison")):
            prepare_gram(gram)
        gram[1, 299] *= 1.000001
        prepare_gram(gram)
        for bad in (np.nan, np.inf, -np.inf, 100000.):
            gram[1, 299] = bad
            with self.assertRaisesRegex(ValueError, "finite symmetric"):
                prepare_gram(gram)
        gram[1, 299] = gram[299, 1] = np.inf
        with self.assertRaisesRegex(ValueError, "finite symmetric"):
            prepare_gram(gram)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "columns divisible by 64"):
            encode(Device(), np.zeros((3, 63), "f4"), self.table)
        with self.assertRaisesRegex(ValueError, "does not match"):
            encode(Device(), np.zeros((3, 64), "f4"), self.table, np.eye(128))
        with self.assertRaisesRegex(ValueError, "calibration energy"):
            prepare_gram(np.zeros((64, 64)))


if __name__ == "__main__":
    unittest.main()
