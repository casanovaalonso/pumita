import json
import sys
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_release_report as report


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.root = Path("runs")
        self.files = {}
        self.probe = dict(prompts_sha256=report.EVAL, runs=[
            dict(prompt=128, generated=64, reused=0, decode_ms=1000, tokens=["private"])
            for _ in range(4)])
        self.speeds = dict(stq=64, h64=64, mixed=64)
        for name in self.speeds:
            self.files[self.root / name / "scores.jsonl"] = b"private\n" * 712
            for n in (178, 712):
                self.files[self.root / name / f"generation-{n}.json"] = json.dumps(self.probe).encode()
        self.enterContext(patch.object(Path, "read_bytes", lambda p: self.files[p]))
        self.compare = self.enterContext(patch.object(report, "compare"))
        self.compare.side_effect = self.result

    def result(self, inputs, runs, checkpoint):
        n = checkpoint or 712
        info = {name: dict(model_sha256=name, inputs_sha256=report.EXPANDED_SHA,
                           engine_sha256="engine", extra="private") for name in self.speeds}
        return dict(scored=n, runs=info, decode_tps=self.speeds, comparisons={
            name: dict(mmlu=dict(count=n, reference_accuracy=hits/n, candidate_accuracy=88/n))
            for name, hits in (("stq_to_mixed", 89), ("h64_to_mixed", 91))})

    def test_scoped_checksums_and_counts(self):
        for n in (178, 712):
            data = report.release(Path("inputs"), self.root, n)
            self.compare.assert_called_with(Path("inputs"), self.root, 178 if n == 178 else None)
            self.assertEqual(data["scope"], "interim_prefix" if n == 178 else "full_including_178")
            self.assertNotIn("private", json.dumps(data))
            for name, hits in dict(stq=89, h64=91, mixed=88).items():
                model = data["models"][name]
                self.assertEqual(model["tasks"]["mmlu"], dict(count=n, correct=hits, accuracy=hits/n))
                self.assertEqual(model["scores_sha256"], sha256(b"private\n" * n).hexdigest())

    def test_missing_or_inconsistent_timing(self):
        del self.speeds["mixed"]
        with self.assertRaisesRegex(ValueError, "Missing"):
            report.release(Path("inputs"), self.root, 178)
        self.speeds["mixed"] = 65
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            report.release(Path("inputs"), self.root, 712)
