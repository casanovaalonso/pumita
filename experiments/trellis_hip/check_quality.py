"""CPU contract tests for the layer study's decoder dispatch."""
import unittest
import numpy as np
from input_basis import bridge
from output_rotation import rotate
from qwen_quality import restore, verify_table, unpack_pair
from qwen_three import TABLE


class RestoreTests(unittest.TestCase):
    def test_packed_pair_shapes(self):
        with self.assertRaises(ValueError):
            unpack_pair("pair1", np.zeros((3, 294912), "u1"))

    def test_external_table(self):
        verify_table(TABLE)
        changed = TABLE.copy()
        changed[19] += 1
        with self.assertRaises(ValueError):
            verify_table(changed)

    def test_roundtrip(self):
        x = np.random.default_rng(42).standard_normal((256,512)).astype("f")
        for name, y in (("balance", x), ("circular", x), ("refined", x), ("input", bridge(x)),
                        ("dual", rotate(bridge(x))), ("output", rotate(x))):
            np.testing.assert_allclose(restore(name, y), x, atol=1e-6)

    def test_no_silent_fallback(self):
        with self.assertRaises(ValueError):
            restore("other", np.zeros((128,128),"f"))


if __name__ == "__main__":
    unittest.main()
