import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from quant_amd.gguf_encoder import encode, prepare_gram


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

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "columns divisible by 64"):
            encode(Device(), np.zeros((3, 63), "f4"), self.table)
        with self.assertRaisesRegex(ValueError, "does not match"):
            encode(Device(), np.zeros((3, 64), "f4"), self.table, np.eye(128))
        with self.assertRaisesRegex(ValueError, "calibration energy"):
            prepare_gram(np.zeros((64, 64)))


if __name__ == "__main__":
    unittest.main()
