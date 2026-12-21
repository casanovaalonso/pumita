import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from tools.quant_amd.gguf_calibration import projection_moment


class GgufCalibrationTests(unittest.TestCase):
    def test_second_moment_preserves_cross_terms(self):
        name = "blk.0.ffn_gate_up_exps.weight"
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows = np.array([[1, 2, 0], [3, 0, -2]], dtype="<f4")
            rows.tofile(path / (name + ".f32"))
            (path / (name + ".count")).write_text("2 3\n", encoding="ascii")
            result = projection_moment(path, name, 3)
            np.testing.assert_array_equal(result, [[5, 1, -3], [1, 2, 0], [-3, 0, 2]])

    def test_incomplete_capture_is_rejected(self):
        name = "blk.0.ffn_down.weight"
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / (name + ".f32")).write_bytes(b"\0" * 8)
            (path / (name + ".count")).write_text("2 3\n", encoding="ascii")
            with self.assertRaisesRegex(ValueError, "Invalid activation capture"):
                projection_moment(path, name, 3)
