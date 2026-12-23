"""Compare the composed input transform to a dense signed Walsh basis."""
import unittest
import numpy as np
from input_basis import bridge, change_basis


class BasisTests(unittest.TestCase):
    def test_signed_h128(self):
        for n in (128, 512):
            rng = np.random.default_rng(n)
            x = rng.normal(size=(2, 31, n)).astype("f")
            w = rng.normal(size=(2, 5, n)).astype("f")
            g = x.swapaxes(-1,-2) @ x
            ww, gg = change_basis(w, g)
            v = np.arange(1, n+1, dtype="uint64")
            signs = 1.-2.*((((v*2654435761) ^ (v*v*2246822519)) >> 31) & 1)
            def dense(a, block):
                h = np.array([[(-1)**((i&j).bit_count()) for i in range(block)]
                              for j in range(block)]) / np.sqrt(block)
                return (a * signs).reshape(-1, block, n//block).transpose(0,2,1) @ h
            ref = dense(w,128)
            got = dense(ww,64).reshape(-1,2,n//128,64).transpose(0,2,3,1)
            np.testing.assert_allclose(got.reshape(ref.shape), ref, atol=8e-7)
            xx = bridge(x)
            np.testing.assert_allclose(gg, xx.swapaxes(-1,-2) @ xx, atol=3e-5)
            np.testing.assert_allclose(bridge(ww), w, atol=8e-7)
            np.testing.assert_allclose(xx @ ww.swapaxes(-1,-2), x @ w.swapaxes(-1,-2), atol=5e-5)

    def test_invalid_width(self):
        with self.assertRaises(ValueError):
            bridge(np.ones((5, 64), "f"))


if __name__ == "__main__":
    unittest.main()
