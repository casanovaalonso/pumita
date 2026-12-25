"""CPU subprocess regressions for bounded fused diagnostic protocol phases."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_fused_eval as fused


SERVER = r"""
import os, sys, time
from pathlib import Path
mode = sys.argv[1]
if mode == 'READY':
    time.sleep(60)
print('READY 512 stop', flush=True)
for line in sys.stdin:
    if line.strip() == 'QUIT':
        if mode == 'QUIT':
            time.sleep(60)
        break
    if mode == 'score':
        time.sleep(60)
    Path(sys.argv[2]).write_bytes(b'rows')
    Path(os.environ['BASALT_H64_TRACE_FILE']).write_bytes(b'routes')
    print('DONE 1 1 1 1 length 0 0 0', flush=True)
"""


class FusedTimeoutTests(unittest.TestCase):
    def test_real_stalled_child_is_killed_and_no_success_receipt_is_published(self):
        real_popen = subprocess.Popen
        real_deadline = fused.reader.deadline
        for phase in ("READY", "score", "QUIT", "success"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                out = root / "out"
                children = []

                def launch(args, **kwargs):
                    kwargs["cwd"] = root
                    child = real_popen([sys.executable, "-u", "-c", SERVER, phase,
                                        str(out / "rows.bin")], **kwargs)
                    children.append(child)
                    return child

                def deadline(proc, seconds, name):
                    # Permit slower Windows startup except when startup itself is under test.
                    seconds = 15 if name == "trace READY" and phase != "READY" else seconds
                    return real_deadline(proc, seconds, name)

                with patch.object(fused, "FORK", root), \
                        patch.object(fused, "inputs", return_value=np.array([[1, 2]], dtype="<i4")), \
                        patch.object(fused, "digest", return_value="fixture-hash"), \
                        patch.object(fused.reader, "WINDOW_BYTES", 4), \
                        patch.object(fused.reader, "evaluation_environment", return_value=os.environ.copy()), \
                        patch.object(fused.subprocess, "Popen", side_effect=launch), \
                        patch.object(fused.reader, "deadline", side_effect=deadline):
                    if phase == "success":
                        fused.trace_leg(out, 4, timeout_s=0.25)
                    else:
                        with self.assertRaisesRegex(TimeoutError, f"trace {phase}"):
                            fused.trace_leg(out, 4, timeout_s=0.25)
                child = children[0]
                self.assertIsNotNone(child.poll())
                self.assertTrue(child.stdin.closed)
                self.assertTrue(child.stdout.closed)
                self.assertTrue((out / "engine.log").exists())
                if phase == "success":
                    report = json.loads((out / "run.json").read_bytes())
                    self.assertEqual(report["ranges"], [[0, 6]])
                    self.assertEqual(set(report), {"indices", "engine", "ranges", "rows", "routes", "eval_sha256"})
                else:
                    self.assertFalse((out / "run.json").exists())

    def test_invalid_deadline_fails_before_launch(self):
        for timeout in (0, -1, float("nan"), float("inf"), 1e30, True, "1"):
            with self.subTest(timeout=timeout), patch.object(fused.subprocess, "Popen") as launch:
                with self.assertRaisesRegex(ValueError, "timeout-s"):
                    fused.trace_leg(Path("unused"), 4, timeout_s=timeout)
                launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
