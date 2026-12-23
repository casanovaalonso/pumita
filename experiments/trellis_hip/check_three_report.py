import unittest

import numpy as np


class ReportTests(unittest.TestCase):
    def test_bad_budget_or_aggregation(self):
        from three_report import validate
        quality = dict(relative_l2=.25, cosine=.9, windows=[.25]*48, mean_window=.25,
                       sha256="d"*64, bytes=226492416)
        for k, v in (("relative_l2", .3), ("bytes", 226492417), ("mean_window", .2)):
            with self.assertRaises(ValueError):
                validate({**quality, k:v}, [1/48]*48)
        validate(quality, [1/48]*48)

    def test_shared_windows_across_layers(self):
        from three_report import paired
        # The paired layer average is identical on every text. Treating the
        # layers as independent observations would invent sampling variance.
        c = np.array([[.25]*48, [.5]*48, [.75]*48])
        b = np.full_like(c, .75)
        m = paired(c, b)
        self.assertEqual(m["mean_delta"], -.25)
        self.assertEqual(m["ci95"], [-.25, -.25])
        self.assertEqual(m["wins"], [48, 48, 0])

    def test_reject_different_decoder(self):
        from three_report import check_decoder
        with self.assertRaises(ValueError):
            check_decoder({"decoder_sha256":"a"*64}, "b"*64)
        with self.assertRaises(ValueError):
            check_decoder({}, "b"*64)
        check_decoder({"decoder_sha256":"b"*64}, "b"*64)

    def test_cross_suite_mismatch(self):
        from three_report import match
        with self.assertRaises(ValueError):
            match({"layer": 33}, {"layer": 3})


if __name__ == "__main__":
    unittest.main()
