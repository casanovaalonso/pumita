"""Run with NumPy and Python only, without loading a HIP runtime."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parents[1] / "experiments/trellis_hip"
sys.path.insert(0, str(HERE))
import qwen_bf16_encode as enc
import qwen_h64 as h64


class BankCoreTests(unittest.TestCase):
    def test_isolated_bf16_encoder_startup(self):
        # Start a new interpreter: earlier tests may have already imported gguf.
        code = r"""
import sys
sys.path.insert(0, sys.argv[1])
class BlockLegacy:
    def find_spec(self, name, *args):
        if name.split('.')[0] in {'gguf', 'trellis', 'qwen_three', 'qwen_layer',
                                  'qwen3_trellis', 'vk_engine', 'vulkan'}:
            raise AssertionError(name)
sys.meta_path.insert(0, BlockLegacy())
import qwen_bf16_run, qwen_bf16_encode, qwen_h64
from pathlib import Path
from unittest.mock import patch
class ReachedHip(Exception):
    pass
with patch.object(qwen_h64, "HipEncoder", side_effect=ReachedHip), \
     patch.object(qwen_bf16_encode, "EXPERTS", 1):
    try:
        qwen_bf16_encode.encode_layer(Path.cwd(), None, None, None, None, None, None)
    except ReachedHip:
        pass
    else:
        raise AssertionError("Encoder did not reach the HIP boundary")
"""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-IB", "-c", code, str(HERE)], cwd=tmp, check=True)

    def test_codebook(self):
        levels = h64.load_levels()
        self.assertEqual(levels.dtype, np.dtype("<f4"))
        self.assertEqual(levels.shape, (4096,))
        self.assertTrue(np.isfinite(levels).all())
        self.assertEqual(sha256(levels).hexdigest(),
                         "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f")

    def test_corrupt_codebook(self):
        data = h64.LEVELS.read_bytes()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "levels.f32le"
            for bad in (data[:-1], data + b"x", bytes([data[0] ^ 1]) + data[1:]):
                path.write_bytes(bad)
                with self.assertRaisesRegex(ValueError, "level table"):
                    h64.load_levels(path)

    def test_moments_and_gate(self):
        x = np.array([[1, 2], [3, 0]], dtype="f")
        np.testing.assert_array_equal(h64.moment(x), [[10, 2], [2, 4]])
        np.testing.assert_array_equal(h64.moment(x[:0]), np.eye(2))
        up = np.array([[0, 1]], dtype="f")
        gate = np.array([[np.log(3), 0]], dtype="f")
        np.testing.assert_allclose(h64.hidden(x, gate, up), [[1.5 * np.log(3)], [0]], rtol=1e-6)

    def test_reject_incompatible_second_session_and_close_both(self):
        closed = []

        @contextmanager
        def factory(dll, width, rows, table, **kw):
            try:
                session = unittest.mock.Mock(search_mode=2)
                session.lib.trellis_ablation.return_value = 3 if width == 2048 else 1
                yield session
            finally:
                closed.append(width)

        with patch.object(h64, "HipEncoder", factory), self.assertRaisesRegex(ValueError, "HIP mode"):
            with ExitStack() as stack:
                h64.open_encoders(stack, HERE, 3, circular=True)
        self.assertEqual(closed, [512, 2048])

    def test_encode_layer_contract_without_gpu(self):
        # Shrink the matrices only. Keep the 16-expert batch, receipt and repeat checks.
        calls = []

        @contextmanager
        def factory(dll, width, rows, table, *, batch_size, circular):
            self.assertEqual((batch_size, circular), (16, True))
            self.assertIn((width, rows), ((4, 4), (2, 4)))
            self.assertEqual(sha256(table).hexdigest(), enc.TABLE_SHA256)
            session = unittest.mock.Mock(search_mode=2)
            session.lib.trellis_ablation.return_value = 3

            def prepare(gram, counts, *, adaptive):
                self.assertTrue(adaptive)
                np.testing.assert_array_equal(counts, [2] + [1]*15)
                np.testing.assert_array_equal(gram[1], np.eye(width))
                if width == 4:
                    np.testing.assert_array_equal(gram[0], np.full((4, 4), 2))
                calls.append(width)

            def encode(weights, *, refit, output_h128):
                self.assertFalse(refit or output_h128)
                self.assertEqual(weights.shape, (16, rows, width))
                return np.tile([11, 12] if width == 4 else [13], (16, 1)).astype("u1")

            session.prepare_moments.side_effect = prepare
            session.encode_batch.side_effect = encode
            yield session

        with tempfile.TemporaryDirectory() as tmp, patch.object(h64, "HipEncoder", factory), \
                patch.multiple(h64, WIDTH=4, MID=2, SIZE=1), \
                patch.multiple(enc, WIDTH=4, MID=2, SIZE=1, EXPERTS=16):
            path = Path(tmp)
            (path / "trellis_tiled.dll").write_bytes(b"fixture")
            gu = np.zeros((16, 4, 4), "<u2")
            down = np.zeros((16, 4, 2), "<u2")
            x = np.full((2, 4), 0x3f80, "<u2")
            rows = [np.arange(2)] + [np.arange(0)]*15
            counts = np.array([len(r) for r in rows])
            bank, _ = enc.encode_layer(path, gu, down, x, rows, counts, sha256(b"fixture").hexdigest())
            np.testing.assert_array_equal(bank[:, :, 0], np.tile([11, 12, 13], (16, 1)))
            self.assertEqual(calls, [4, 4, 2, 2])


if __name__ == "__main__":
    unittest.main()
