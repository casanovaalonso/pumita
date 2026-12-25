"""CPU-only parity checks with tiny hand-computable examples."""
import json
import math
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/trellis_hip"))
import qwen_moment_parity as parity


class CircularTests(unittest.TestCase):
    def test_import_does_not_load_teacher_or_encoder_modules(self):
        code = '''
import sys
sys.path.insert(0, sys.argv[1])
class BlockTeacher:
    def find_spec(self, name, *args):
        if name.startswith('qwen_bf16') or name.split('.')[0] in {'qwen_h64', 'hip_encoder', 'torch', 'gguf'}:
            raise AssertionError(name)
sys.meta_path.insert(0, BlockTeacher())
import qwen_moment_parity
from pumita.quantizers._reference import circular_blocks
assert qwen_moment_parity._circular is circular_blocks
'''
        subprocess.run([sys.executable, "-IB", "-c", code,
                        str(ROOT / "experiments/trellis_hip")], check=True)

    def test_independent_serial_decoder_including_first_five_states(self):
        blocks = np.random.default_rng(721).integers(0, 256, (32, 18), dtype="u1")
        blocks[:, :2] = [0, 56]  # 0.5 in little-endian FP16
        table = np.arange(4096, dtype="f")
        expected = []
        for block in blocks:
            word = int.from_bytes(block[2:].tobytes(), "little")
            state = 0
            for step in range(59, 64):
                state = 4 * state + ((word >> (2 * step)) & 3)
            row = []
            for step in range(64):
                state = (4 * state + ((word >> (2 * step)) & 3)) % 4096
                row.append(0.5 * state)
            expected.append(row)
        np.testing.assert_array_equal(parity._circular(blocks, table), expected)


class GramTests(unittest.TestCase):
    def test_batch_is_a_joint_norm_and_asymmetry_is_visible(self):
        x = np.array([[[3, 0], [0, 0]], [[0, 0], [0, 4]]], "f")
        y = x.copy()
        y[0, 0, 0] += 1
        y[1, 0, 1] = 2
        result = parity.compare_grams(x, y)
        json.dumps(result, allow_nan=False)
        self.assertIs(result["exact"], False)
        self.assertAlmostEqual(result["relative_frobenius"], math.sqrt(5) / 5)
        self.assertEqual(result["max_abs"], 2)
        self.assertEqual(result["reference_max_asymmetry"], 0)
        self.assertEqual(result["candidate_max_asymmetry"], 2)
        a, b = result["per_expert"]
        self.assertAlmostEqual(a["relative_frobenius"], 1 / 3)
        self.assertAlmostEqual(b["relative_frobenius"], 1 / 2)
        self.assertEqual(b["candidate_max_asymmetry"], 2)

    def test_zero_norm_and_signed_zero(self):
        x = np.zeros((1, 2, 2), "f")
        self.assertIs(parity.compare_grams(x, x)["exact"], True)
        signed = parity.compare_grams(x, -x)
        self.assertIs(signed["exact"], False)
        self.assertEqual(signed["relative_frobenius"], 0)
        changed = parity.compare_grams(x, x + 1)
        self.assertIsNone(changed["relative_frobenius"])
        self.assertEqual(changed["max_abs"], 1)
        json.dumps(changed, allow_nan=False)

    def test_fp64_difference(self):
        x = np.full((1, 1, 1), np.finfo("f").max, "f")
        self.assertEqual(parity.compare_grams(x, -x)["relative_frobenius"], 2)

    def test_invalid_inputs(self):
        x = np.ones((1, 2, 2), "f")
        for bad in (x[0], x[:0], x[:, :1], x.astype("d"), x * np.inf, x * np.nan):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                parity.compare_grams(bad, bad)
        with self.assertRaises(ValueError):
            parity.compare_grams(x, x[:, :1, :1])


class PackedTests(unittest.TestCase):
    def setUp(self):
        self.size = patch.object(parity, "SIZE", 36)
        self.size.start()
        self.addCleanup(self.size.stop)
        self.bank = np.zeros((3, 3, 36), "u1")
        self.bank[:, :, 1::18] = 0x3c  # All scales are FP16 1.0.

    def test_identical(self):
        result = parity.compare_packed(self.bank, self.bank.copy())
        json.dumps(result, allow_nan=False)
        self.assertIs(result["exact"], True)
        self.assertEqual(result["differing_blocks"], 0)
        self.assertEqual(result["changed_blocks_relative_l2"], 0)

    def test_overlapping_changes_and_circular_wrap(self):
        y = self.bank.copy()
        y[0, 0, 1] = 0x40              # scale 2
        y[0, 0, 35] = 0x40             # last symbol 1, affects six values
        y[2, 2, [1, 2]] = [0x40, 1]   # both scale and first symbol
        # A nonzero 12-bit window has level 2, all others have level 1.
        table = np.full(4096, 2, "f")
        table[0] = 1
        with patch.object(parity, "_levels", return_value=table), \
                patch.object(parity, "_CHUNK_BLOCKS", 1):
            result = parity.compare_packed(self.bank, y)
        json.dumps(result, allow_nan=False)
        self.assertIs(result["exact"], False)
        self.assertEqual(result["differing_experts"], 2)
        self.assertEqual(result["differing_blocks"], 3)
        self.assertEqual(result["differing_scale_blocks"], 2)
        self.assertEqual(result["differing_code_blocks"], 2)
        self.assertEqual(result["differing_bytes"], 4)
        expected = math.sqrt((64 + 6 + 58 + 6 * 9) / (3 * 64))
        self.assertAlmostEqual(result["changed_blocks_relative_l2"], expected)

    def test_multiple_bytes_in_one_block_and_unequal_reference_energies(self):
        x = self.bank
        x[0, 0, 19] = 0x40
        y = x.copy()
        y[0, 0, 2:18] = 255
        y[0, 0, 18:20] = [1, 0x3c]  # 2 -> 1 + 2**-10
        table = np.ones(4096, "f")
        table[4095] = 3
        with patch.object(parity, "_levels", return_value=table):
            report = parity.compare_packed(x, y)
        self.assertEqual(report["differing_bytes"], 18)
        self.assertEqual(report["differing_blocks"], 2)
        self.assertEqual(report["differing_code_blocks"], 1)
        self.assertEqual(report["differing_scale_blocks"], 1)
        expected = math.sqrt((4 + (1 - 2**-10)**2) / 5)
        self.assertAlmostEqual(report["changed_blocks_relative_l2"], expected)

    def test_invalid_inputs_including_unchanged_scales(self):
        x = self.bank
        for bad in (x[0], x[:0], x[:, :2], x[:, :, :18], x.astype("i")):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                parity.compare_packed(bad, bad)
        with self.assertRaises(ValueError):
            parity.compare_packed(x, x[:1])
        for bits in (0, 0x68d6, 0x7c00, 0x7fff, 0x8001):
            x[-1, -1, 18:20] = [bits & 255, bits >> 8]
            with self.subTest(bits=bits), self.assertRaisesRegex(ValueError, "scale"):
                parity.compare_packed(x, x)


if __name__ == "__main__":
    unittest.main()
