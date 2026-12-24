import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_placement_abba as bench


def mock_leg(ms):
    def row(n):
        return dict(prompt=128, generated=n, tokens=list(range(n)), decode_ms=ms,
                    prefill_ms=1000, finish="length", reused=0, protocol=["DONE"]+["0"]*8)
    return dict(model="h64", warmup=row(64), runs=[row(512) for _ in range(4)],
                engine_sha256="engine", model_sha256="weights", eval_sha256="prompts")


class PlacementABBA(unittest.TestCase):
    def test_explicit_frequency_control_gets_both_outer_legs(self):
        a, b = Path("freq.prof"), Path("coactive.prof")
        self.assertEqual(bench.order(a, b), (a, b, b, a))
        with self.assertRaises(ValueError):
            bench.order(b, b)

    def test_partial_cache_rounded_to_full_is_rejected(self):
        log = ("profile A.prof: 10240 ranked pairs\n"
               "pre-filled 10240 of 10240 slots from the profile\n"
               "token graph hit path: 10240 resident experts, decided on the device\n"
               "(100%), peer GPU 0.0 GiB (0%), RAM 0.0 GiB (0%), file (SSD) 0.0 GiB")
        bench.check_cache(log, Path("A.prof"))
        with self.assertRaises(ValueError):
            bench.check_cache(log.replace("10240 resident", "10239 resident"), Path("A.prof"))
        with self.assertRaises(ValueError):
            bench.check_cache(log.replace("pre-filled 10240", "pre-filled 10239"), Path("A.prof"))

    def test_pool_times_not_rates(self):
        rows = [mock_leg(t) for t in (4000, 4000, 4000, 6000)]
        result = bench.summarize(rows)
        self.assertAlmostEqual(result["decode_gain_pct"], 25)
        self.assertAlmostEqual(result["candidate"]["prefill_tps"], 128)
        self.assertEqual(result["candidate"]["decode_tps"], 128)
        self.assertEqual(result["control"]["tokens"], 4096)

    def test_fail_closed(self):
        ref = mock_leg(5000)
        for key in ("engine_sha256", "model_sha256", "eval_sha256", "model", "runs", "warmup"):
            leg = copy.deepcopy(ref)
            if key == "runs":
                leg[key][-1]["tokens"][-1] += 1
            elif key == "warmup":
                leg[key]["tokens"][0] += 1
            else:
                leg[key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                bench.summarize([ref, leg, ref, ref])
        with self.assertRaises(ValueError):
            bench.summarize([ref] * 3)

    def test_bad_profile_cannot_use_device(self):
        with self.assertRaises(ValueError):
            bench.check_profile(bytes(20+10240*4))
        header = bytes.fromhex("0100000028000000000100000028000000280000")
        with self.assertRaises(ValueError):
            bench.check_profile(header + bytes(10240*4))
