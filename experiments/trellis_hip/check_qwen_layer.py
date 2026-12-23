import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from qwen_layer import errors, routing, accumulate, check_repeat, window_errors, moments


class LayerTests(unittest.TestCase):
    def test_protect_control(self):
        from qwen_layer import validate_destination
        with TemporaryDirectory() as d:
            path = Path(d) / "run"
            for suffix in (".bin", ".json", "-quality.json"):
                with self.assertRaises(ValueError):
                    validate_destination(path, Path(d) / ("run" + suffix), False)
            path.with_suffix(".bin").write_bytes(b"old")
            with self.assertRaises(ValueError):
                validate_destination(path, None, True)

    def test_reject_stale_payload(self):
        from qwen_layer import read_payload
        with TemporaryDirectory() as d:
            path = Path(d) / "run"
            path.with_suffix(".bin").write_bytes(b"old")
            path.with_suffix(".json").write_text('{"sha256":"wrong"}')
            with self.assertRaises(ValueError):
                read_payload(path)

    def test_tail_wrap(self):
        from qwen_layer import decode_circular
        rng = np.random.default_rng(42)
        codes = rng.integers(0, 4, size=(5, 64), dtype="u1")
        blocks = np.zeros((5, 18), "u1")
        blocks[:, 1] = 0x3c  # FP16 1.0
        for i in range(64):
            blocks[:, 2+i//4] |= codes[:, i] << (2*(i%4))
        expected = np.array([[sum(int(row[(i-j)%64]) << (2*j) for j in range(6))
                              for i in range(64)] for row in codes])
        np.testing.assert_array_equal(decode_circular(blocks, np.arange(4096, dtype="f")), expected)

    def test_routes_and_mixture(self):
        x = np.eye(2, dtype="f")
        logits = np.array([[0, 0, -1], [1, 0, 1]], dtype="f")
        ids, p = routing(x, logits.T, 2)
        np.testing.assert_array_equal(ids, [[0, 1], [0, 2]])
        out = np.zeros_like(x)
        for expert in range(3):
            i, j = np.nonzero(ids == expert)
            accumulate(out, i, p[i, j], x[i] * (expert + 1))
        np.testing.assert_array_equal(out, [[1.5, 0], [0, 2]])
        self.assertAlmostEqual(errors(out, out * 2)["relative_l2"], 1.)
        self.assertAlmostEqual(errors(out, out * 2)["cosine"], 1.)

    def test_check_repeat(self):
        x = np.zeros(20, dtype="u1")
        y = x.copy()
        y[-1] = 1
        with self.assertRaises(ValueError):
            check_repeat(x, y)

    def test_isolated_windows(self):
        x = np.ones((512, 2), "f")
        y = x.copy()
        y[256:] *= 2
        self.assertEqual(window_errors(x, y), [0., 1.])

    def test_dev_does_not_change_fit(self):
        x = np.ones((16386, 2), "f")
        ids = np.zeros((len(x), 1), dtype=int)
        w = [np.eye(2, dtype="f")] * 2
        before = moments(x, ids, 0, w)
        x[16384:] = 9999
        np.testing.assert_array_equal(moments(x, ids, 0, w), before)


if __name__ == "__main__":
    unittest.main()
