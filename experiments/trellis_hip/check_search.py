"""CPU checks for time-based, exact-only search selection."""
import unittest
from search_tune import CONFIGS, choose, validate_equal, verify_control


class SelectionTests(unittest.TestCase):
    def records(self):
        return {key: [10., 11., 10.] for key in CONFIGS}

    def test_exact(self):
        validate_equal(("a", "b"), ("a", "b"))
        for digest in [("c", "b"), ("a", "c")]:
            with self.assertRaises(ValueError):
                validate_equal(("a", "b"), digest)

    def test_stable_winner(self):
        a, b = self.records(), self.records()
        a["global-384"] = [5., 100., 5.]
        b["global-384"] = [5.] * 3
        self.assertEqual(choose([a, b]), "global-384")
        b["global-384"] = [12.] * 3
        self.assertEqual(choose([a, b]), "lds-256")

    def test_small_change(self):
        a = self.records()
        a["lds-512"] = [9.9] * 3
        self.assertEqual(choose([a]), "lds-256")

    def test_bad_data(self):
        for bad in [[], [float("nan")], [-1], [0]]:
            a = self.records()
            a["lds-256"] = bad
            with self.assertRaises(ValueError):
                choose([a])

    def test_control_coverage(self):
        case = dict(weights="ab", shape=[32, 1024, 512], trial_packed=["cd", "ef"])
        ref = dict(table="lookup", cases={"1-last": case})
        verify_control(ref, ref)
        for cases in [{}, {"1-last": dict(case, weights="bad")},
                      {"1-last": dict(case, trial_packed=["cd", "ee"])}]:
            with self.assertRaises(ValueError):
                verify_control(ref, dict(ref, cases=cases))


if __name__ == "__main__":
    unittest.main()
