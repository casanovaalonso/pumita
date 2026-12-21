import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import reference


class TestSaturation(unittest.TestCase):
    def test_normalized_case_reaches_positive_tanh_plateau(self):
        w1 = torch.zeros(2, reference.DIM)
        w1[1, 123] = -2.0
        case = reference.make_cases(w1)["saturation"]
        for key in ("shortcut", "shared_input"):
            self.assertAlmostEqual(case[key].square().mean().sqrt().item(), 1.0, places=5)

        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                h = w1.to(dtype) @ case["shared_input"].to(dtype)
                self.assertGreater(torch.tanh(h.float()[1] / reference.CLAMP).item(), 0.99)
                report = reference._check_shared_saturation(h)
                self.assertEqual(report["positive_saturated_count"], 1)

    def test_linear_regime_and_negative_plateau_do_not_pass(self):
        with self.assertRaisesRegex(AssertionError, "saturation"):
            reference._check_shared_saturation(torch.tensor([-150.0, 7.0]))
