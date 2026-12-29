"""Cross-check release results and MTP calibration without a GPU."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/trellis_hip"))
import qwen4_mtp_replay as replay
import qwen4_mtp_encode as encode
from serve_qwen_h64 import launch_environment


class MtpTests(unittest.TestCase):
    def test_release(self):
        results = ROOT / "results/qwen4-caldera"
        data = json.loads((results / "mtp.json").read_text())
        engines = set()
        for version, pack in (("2.25", "uniform"), ("2.75", "d275")):
            runs = data["release"][version]
            self.assertEqual(set(runs), {"plain", "stock", "q2", *replay.BANKS})
            ref = json.loads((results / f"live-{pack}.json").read_text())["runs"][0]
            original = replay.DIGESTS[replay.MODEL if pack == "uniform" else replay.D275]
            for arm, run in runs.items():
                engines.add(run["engine_sha256"])
                expected = original if arm in ("plain", "stock") else replay.REBUILT[pack]
                self.assertEqual(run["model_sha256"], expected)
                self.assertEqual(run["bank_sha256"], replay.BANKS.get(arm))
                self.assertEqual(run["spec"], 0 if arm == "plain" else 4)
                self.assertEqual(run["matches"], [True] * 5)
                rows = run["measured"]
                self.assertEqual([x["sha256"] for x in rows], [x["sha256"] for x in ref["measured"]])
                timed = sum(r["visible"] - 1 for r in rows)
                self.assertAlmostEqual(run["stream_tps"], 1000 * timed / sum(r["stream_ms"] for r in rows))
                self.assertEqual(sum(r["offered"] for r in rows) > 0, arm != "plain")
        self.assertEqual(len(engines), 1)
        cal = data["calibration"]
        self.assertEqual(cal["sha256"], replay.BANKS["cal"])
        self.assertEqual(cal["teacher"], replay.REBUILT["uniform"])
        self.assertEqual(sum(cal["counts"]), 8 * sum(cal["steps"]))
        self.assertEqual(cal["counts"].count(0), 7)
        self.assertEqual(sum(run["matches"] for run in data["experiment"]["runs"]), 144)

    def test_pinned_launcher_ignores_external_bank(self):
        with patch.dict("os.environ", {replay.BANK_ENV: "wrong.bin"}):
            self.assertNotIn(replay.BANK_ENV, launch_environment(Path("sdk/bin"), "0"))

    def test_trace_validation(self):
        self.assertEqual(encode.TRACE.itemsize, 8240)
        with tempfile.TemporaryDirectory() as folder:
            trace = Path(folder) / "fit.rows"
            for length in (0, 8239, 8240):
                trace.write_bytes(bytes(length))
                with self.assertRaises(ValueError):
                    encode.routes(trace, None)
        self.assertEqual(encode.routes(None, None)[2].sum(), 0)
