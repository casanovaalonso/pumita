"""Keep the old layer helpers usable with the shared circular codec."""
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/trellis_hip"))
import qwen_layer as layer
sys.path.insert(0, str(ROOT / "tests/reference"))
import trellis


class LegacyDecodeTests(unittest.TestCase):
    def test_helpers_import_without_historical_model_backends(self):
        code = '''
import sys
sys.path.insert(0, sys.argv[1])
class BlockBackend:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'gguf', 'qwen3_trellis', 'trellis', 'vk_engine', 'torch'}:
            raise AssertionError(name)
sys.meta_path.insert(0, BlockBackend())
import qwen_layer
assert qwen_layer.levels().shape == (4096,)
'''
        subprocess.run([sys.executable, "-IB", "-c", code,
                        str(ROOT / "experiments/trellis_hip")], check=True)

    def test_circular_and_reset_keep_distinct_serial_state_semantics(self):
        rng = np.random.default_rng(9070)
        blocks = rng.integers(0, 256, (6, 18), dtype="u1")
        blocks[:, :2] = [0, 56]  # 0.5 in little-endian FP16.
        table = np.arange(4096, dtype="f")
        for circular in (False, True):
            expected = []
            for block in blocks:
                word = int.from_bytes(block[2:].tobytes(), "little")
                state = 0
                if circular:
                    for i in range(59, 64):
                        state = (state << 2) | ((word >> (2 * i)) & 3)
                row = []
                for i in range(64):
                    state = ((state << 2) | ((word >> (2 * i)) & 3)) & 4095
                    row.append(table[state] * .5)
                expected.append(row)
            expected = trellis.inverse(np.asarray(expected).reshape(3, 128)).astype("f")
            with patch.object(layer, "levels", return_value=table):
                actual = layer.decode_our(blocks, (3, 128), circular=circular)
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()
