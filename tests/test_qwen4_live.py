"""CPU replay of the five-task timing protocol."""
from hashlib import sha256
from io import BytesIO
import json
from statistics import median
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen4_live as live


class LiveTests(unittest.TestCase):
    def test_saved_build_comparisons(self):
        results = live.FIXTURE.parents[2] / "results/qwen4-caldera"
        for pack in ("uniform", "d275"):
            expected = None
            control = None
            for prefix in ("live-", "live-reuse-"):
                data = json.loads((results / f"{prefix}{pack}.json").read_text())
                self.assertEqual(data["pack"], pack)
                self.assertEqual(data["prompts_sha256"], sha256(live.FIXTURE.read_text().encode()).hexdigest())
                self.assertTrue(data["identical"])
                self.assertEqual([r["leg"] for r in data["runs"]], ["A1", "B1", "B2", "A2", "A3", "B3"])
                for run in data["runs"]:
                    rows = run["measured"]
                    self.assertEqual([r["name"] for r in rows], [name for name, _, _ in live.cases()])
                    hashes = [r["sha256"] for r in rows]
                    expected = expected or hashes
                    self.assertEqual(hashes, expected)
                    pair = prefix == "live-reuse-"
                    control = control or run["engine_sha256"]
                    self.assertEqual(run["engine_sha256"] != control, pair and run["leg"][0] == "B")
                    self.assertEqual(run["spec"], 8 if pair or run["leg"][0] == "B" else 0)
                    self.assertEqual(run["timed"], sum(r["visible"] - 1 for r in rows))
                    self.assertAlmostEqual(run["stream_tps"], 1000 * run["timed"] / sum(r["stream_ms"] for r in rows))
                    self.assertAlmostEqual(run["native_tps"], 1000 * sum(r["tokens"] for r in rows)
                                           / sum(r["decode_ms"] for r in rows))
                for arm in "AB":
                    for key in ("stream_tps", "native_tps"):
                        values = [r[key] for r in data["runs"] if r["leg"].startswith(arm)]
                        self.assertEqual(data["median"][arm][key], median(values))

    def test_upstream_fixture(self):
        self.assertEqual(len(list(live.cases())), 5)
        self.assertEqual(sha256(live.FIXTURE.read_text().encode()).hexdigest(),
                         "79bb3aa39884035aa60822246a16431bc6b0fd23f9c4ba141ec24f1683675534")

    stopped = b"T 1\nT 2\nT 248046\nDONE 3 2 5 10 stop 1 2 0 0 0 0 0 0.0 2 0 2\n"
    capped = b"T 3\nT 4\nT 5\nDONE 3 2 5 20 length 0 2 0 0 0 0 0 0.0 2 0 3\n"

    def replay(self, data):
        header = (b"INFO quant=X spec=8 kv=fp16 lookup=3 eos_ids=248044,248046 "
                  b"expert_slots=10240 spill_experts=0 vram_free_mib=512\nREADY 1024 stop\n")
        proc = Mock(stdin=BytesIO(), stdout=BytesIO(header + data))
        proc.wait.return_value = 0
        with patch.object(live, "cases", return_value=[("a", 3, [0, 3]), ("b", 3, [4, 5])]), \
                patch.object(live, "perf_counter_ns", side_effect=[1, 10000001, 50000000, 65000000]):
            result = live.panel(proc, BytesIO(), "X", 8)
        self.assertEqual(proc.stdin.getvalue(), b"GEN 3 temperature=0 0,3\nGEN 3 temperature=0 4,5\nQUIT\n")
        return result

    def test_two_clocks_and_both_stops(self):
        for stop in (b"248046", b"248044"):
            r = self.replay(self.stopped.replace(b"248046", stop) + self.capped)
            self.assertEqual([x["visible"] for x in r["measured"]], [2, 3])
            self.assertEqual((r["timed"], r["stream_tps"], r["native_tps"]), (3, 120, 200))

    def test_reject_bad_endings_reuse_offload_and_bad_counters(self):
        for old, new in ((b"stop", b"length"), (b"248046", b"9"), (b"T 2", b"T 248044"),
                         (b"1 2 0", b"1 2 1"), (b"1 2 0", b"3 2 0"), (b"2 0 2\n", b"2 1 2\n")):
            with self.subTest(new=new), self.assertRaises(ValueError):
                self.replay(self.stopped.replace(old, new) + self.capped)


if __name__ == "__main__":
    unittest.main()
