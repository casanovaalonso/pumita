import unittest
import numpy as np
from tools.trellis_residual import encode, decode


class ResidualTest(unittest.TestCase):
    def test_sizes_and_planes(self):
        x = np.tile(np.array([1.,-1.,3.,-3.], dtype='f4'), (20, 16))
        for rate in (2.25, 2.5, 3.375, 3.5, 3.75, 4., 4.5):
            payload = encode(x, rate)
            self.assertEqual(len(payload)*8/x.size + 2.25, rate)
            y = decode(payload, x.shape, rate)
            if rate <= 3.5:
                self.assertEqual(np.count_nonzero(y), round(x.size*(rate-2.25)/1.25))
            else:
                self.assertEqual(np.count_nonzero(y == x), round(x.size*(rate-3.5)))
            np.testing.assert_array_equal(y[y!=0] > 0, x[y!=0] > 0)
            with self.assertRaises(ValueError):
                decode(payload + b'x', x.shape, rate)
            if payload:
                with self.assertRaises(ValueError):
                    decode(payload[:-1], x.shape, rate)

    def test_invalid_rate(self):
        for rate in (-1, 2, 4.6, float('nan')):
            with self.assertRaises(ValueError):
                encode(np.ones((1,64)), rate)


if __name__ == '__main__':
    unittest.main()
