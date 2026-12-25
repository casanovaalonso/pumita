"""CPU-only checks for fixed-prefix scoring and invalid server results."""
from pathlib import Path
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_caldera_eval as evaluator
from qwen_caldera_eval import check_scores


class ScoreTests(unittest.TestCase):
    def test_abort_before_ready_records_exit_and_never_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"test"
            pack = root/"pack"
            pack.write_bytes(b"pack")
            self.enterContext(patch.object(evaluator, "MODELS", {"h64": pack}))
            self.enterContext(patch.object(evaluator, "digest", return_value=evaluator.EVAL))
            self.enterContext(patch.object(evaluator, "evaluation_environment",
                                           return_value={"HIP_VISIBLE_DEVICES": "0"}))
            self.enterContext(patch.object(evaluator.np, "fromfile",
                                           return_value=evaluator.np.zeros(2048*256, "i")))
            proc = self.enterContext(patch.object(evaluator.subprocess, "Popen")).return_value
            proc.stdout = []
            proc.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "before READY"):
                evaluator.run("h64", out, 0, 4, False, monitor=False)
            report = json.loads((out/"run.json").read_bytes())
            self.assertFalse(report["passed"])
            self.assertEqual(report["exit"], 1)
            self.assertEqual(report["scores"], [])
            proc.stdin.write.assert_not_called()

    def test_fixed_prefix_contract(self):
        done = "DONE 127 129 123 345 length 0 0 0 0 0 0 0 0.0 129 0 127".split()
        valid = dict(protocol=done, prompt=129, generated=127, finish="length", reused=0,
                     tokens=[0]*126+[248319])
        check_scores(valid)
        for key, value in (("prompt", 128), ("generated", 126), ("finish", "stop"), ("reused", 1),
                           ("tokens", [0]*127), ("tokens", [248320]*127), ("tokens", [1]*126),
                           ("protocol", done[:-1]), ("protocol", done[:-3]+["128", "1", "127"])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_scores({**valid, key: value})
