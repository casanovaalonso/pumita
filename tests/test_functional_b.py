import unittest

from experiments.domain.functional import TASKS, grade


class FunctionalTests(unittest.TestCase):
    def test_reference_expressions(self):
        answers = {
            "sum_pair": " a + b",
            "rectangle_perimeter": " 2 * (width + height)",
            "remaining_minutes": " minutes % 60",
            "full_boxes": " items // capacity",
            "midpoint": " (a + b) / 2",
            "squared_distance": " (x - y) ** 2",
            "undo_offset": " -offset",
            "seconds": " hours * 3600 + minutes * 60",
            "triangle_area": " base * height / 2",
            "last_digit_removed": " n // 10",
        }
        self.assertEqual(len(TASKS), 10)
        self.assertEqual({t["id"] for t in TASKS}, set(answers))
        for task in TASKS:
            with self.subTest(task=task["id"]):
                self.assertTrue(task["prompt"].endswith("\n    return"))
                self.assertEqual(grade(task, answers[task["id"]]),
                                 dict(compiled=True, passed=True, reason="ok"))

    def test_failures(self):
        for suffix, reason in [
            (" a - b", "wrong"), (" a +", "syntax"), (" 1 / 0", "arithmetic"),
            (" __import__('os')", "unsupported"), (" a.__class__", "unsupported"),
            (" globals", "unsupported"), (" a + b; print(0)", "unsupported"),
            (" True", "unsupported"), (" 2 ** 1000000000", "unsupported"),
            (" 1000000 * 1000000", "unsupported"), (" 1e500", "unsupported"),
            (" a + b\n    print(0)", "unsupported"), ("", "unsupported"),
            ("a + b", "unsupported"),
        ]:
            with self.subTest(suffix=suffix):
                self.assertEqual(grade(TASKS[0], suffix),
                                 dict(compiled=reason != "syntax", passed=False, reason=reason))
