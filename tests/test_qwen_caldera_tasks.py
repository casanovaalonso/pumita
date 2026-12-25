"""CPU-only protocol and restart checks for the Qwen4 task driver."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
import qwen_caldera_tasks as tasks


# A separate process exercises the actual pipes, DONE framing and append-only
# binary output. Half the mass belongs to a token outside the four options.
SERVER = r"""
import math, os, struct, sys
from pathlib import Path
mode = os.environ.get("TEST_FAILURE")
args = sys.argv[1:]
assert args[:2] == ["--serve", "--model"]
assert Path(args[2]).read_bytes() == b"pack"
assert args[3:13] == ["--gpu", "0", "--max-context", "512", "--prompt-cache", "0",
                      "--spec", "0", "--ple-io", "direct"]
assert args[13] == "--ppl-out"
print("READY 512 stop", flush=True)
with open(args[14], "ab") as rows:
    for i, line in enumerate(sys.stdin):
        if line.strip() == "QUIT":
            sys.exit(7 if mode == "exit" else 0)
        with open("requests.txt", "a") as log:
            log.write(line)
        if mode == "change":
            Path(args[2]).write_bytes(b"changed")
        if mode == "second" and i == 1:
            print("ERR bad request", flush=True)
            break
        if mode == "eof":
            break
        ids = list(map(int, line.split()[-1].split(",")))
        n = len(ids) - 1
        token = ids[-1]
        print("RESUME 0")
        print("T", token if mode != "token" else 5)
        row = struct.pack("<qi", n if mode == "position" else n-1, 0 if mode == "target" else token)
        lp = [-100.] * 248320
        lp[:5] = [math.log(p) for p in [.5, .1, .2, .15, .05]]
        if mode == "unnormalized":
            lp[0] = -100.
        if mode == "nan":
            lp[-1] = float("nan")
        row += struct.pack("<248320f", *lp)
        rows.write(row[:-1] if mode == "short" else row)
        rows.flush()
        print("DONE 1", n, "1.0 0.1 length 0 0", int(mode=="reuse"), "0 0 0 0 0.0", n, "0 1", flush=True)
"""


class TaskTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.engine = self.root/"bin/basalt.exe"
        self.engine.parent.mkdir()
        self.engine.write_bytes(b"engine")
        self.model = self.root/"model.basalt"
        self.model.write_bytes(b"pack")
        self.inputs = self.root/"inputs.jsonl"
        self.out = self.root/"out"
        self.first = dict(id="m:1", task="mmlu", tokens=[7, 8], choices=[1, 2, 3, 4], answer=1)
        self.second = dict(self.first, id="a:2", task="arc_challenge", tokens=[7, 8, 9], answer=3)
        self.write_inputs(self.first, self.second)
        (self.root/"gpu.lock").touch()
        (self.root/"paired-development").mkdir()
        (self.root/"paired-development/pairs.lock").touch()
        self.enterContext(patch.object(tasks, "WORK", self.root))
        self.enterContext(patch.dict(os.environ, HIP_VISIBLE_DEVICES="0"))
        self.enterContext(patch.object(tasks, "evaluation_environment", side_effect=lambda _: os.environ.copy()))
        start = subprocess.Popen

        def fake_engine(args, **kwargs):
            self.assertEqual(Path(args[0]), self.engine)
            return start([sys.executable, "-B", "-c", SERVER, *args[1:]], **kwargs)

        self.enterContext(patch.object(subprocess, "Popen", fake_engine))

    def write_inputs(self, *items):
        self.inputs.write_text("".join(json.dumps(item)+"\n" for item in items))

    def evaluate(self, **kw):
        tasks.run(self.inputs, self.engine, self.model, self.out, **kw)

    def results(self):
        return [json.loads(line) for line in (self.out/"scores.jsonl").read_bytes().splitlines()]

    def test_single_row_even_if_correct_answer_is_not_first(self):
        self.evaluate()
        self.assertEqual((self.root/"requests.txt").read_text().splitlines(), [
            "GEN 1 score=1 score_top=0 ppl_t=1 7,8,1",
            "GEN 1 score=2 score_top=0 ppl_t=1 7,8,9,1"])
        first, second = self.results()
        self.assertEqual((first["prediction"], first["correct"], second["correct"]), (1, True, False))
        for value, p in zip(first["logprobs"], [.1, .2, .15, .05], strict=True):
            self.assertAlmostEqual(value, math.log(p), places=6)
        receipt = json.loads((self.out/"complete.json").read_bytes())
        self.assertEqual(receipt["scores_sha256"], hashlib.sha256((self.out/"scores.jsonl").read_bytes()).hexdigest())
        self.assertFalse(list(self.out.rglob("*.bin")))

    def test_failure_retains_only_valid_prefix_and_resume_skips_it(self):
        with patch.dict(os.environ, TEST_FAILURE="second"), self.assertRaisesRegex(RuntimeError, "bad request"):
            self.evaluate()
        self.assertEqual([x["id"] for x in self.results()], ["m:1"])
        self.assertFalse((self.out/"complete.json").exists())
        self.evaluate()
        self.evaluate()
        self.assertEqual([x["id"] for x in self.results()], ["m:1", "a:2"])
        self.assertEqual(len((self.root/"requests.txt").read_text().splitlines()), 3)

    def test_bad_rows_or_process_failure_never_complete(self):
        for mode in ("token", "reuse", "position", "target", "short", "nan", "unnormalized", "eof", "exit", "change"):
            self.out = self.root/mode
            with self.subTest(mode=mode), patch.dict(os.environ, TEST_FAILURE=mode):
                with self.assertRaises((ValueError, RuntimeError)):
                    self.evaluate()
                self.assertFalse((self.out/"complete.json").exists())
                self.assertLess(len(self.results()), 2)

    def test_torn_line_is_rescored_but_modified_probability_is_rejected(self):
        self.evaluate(stop=1)
        path = self.out/"scores.jsonl"
        prefix = path.read_bytes()
        path.write_bytes(prefix + b'{"id":"a:2",')
        self.evaluate(stop=1)
        self.assertEqual(path.read_bytes(), prefix)
        first, = self.results()
        first["logprobs"][0] -= 0.1
        path.write_bytes((json.dumps(first, sort_keys=True, separators=(",", ":"))+"\n").encode())
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_invalid_inputs_rejected_before_launch(self):
        for key, bad in (("id", "m:1"), ("task", ""), ("tokens", []), ("tokens", [False]),
                         ("tokens", [-1]), ("tokens", [248320]), ("tokens", [1]*504),
                         ("choices", [1, 2, 2, 3]), ("choices", [1, 2, 3, 248320]),
                         ("answer", False), ("answer", -1), ("answer", 4)):
            self.write_inputs(self.first, dict(self.second, **{key: bad}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.evaluate()
        self.assertFalse((self.root/"requests.txt").exists())

    def test_partial_run_pins_all_three_files_and_rejects_bad_prefix(self):
        self.evaluate(stop=1)
        self.assertFalse((self.out/"complete.json").exists())
        identity = json.loads((self.out/"run.json").read_bytes())
        for key, file in (("engine", self.engine), ("model", self.model), ("inputs", self.inputs)):
            raw = file.read_bytes()
            self.assertEqual(identity[key+"_sha256"], hashlib.sha256(raw).hexdigest())
            file.write_bytes(raw.replace(b"7", b"6") if file == self.inputs else raw[::-1])
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.evaluate()
            file.write_bytes(raw)
        path = self.out/"scores.jsonl"
        path.write_bytes(path.read_bytes().replace(b"m:1", b"m:2"))
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_wrong_adapter_and_busy_lock_rejected(self):
        with patch.dict(os.environ, HIP_VISIBLE_DEVICES="0,1"), self.assertRaises(ValueError):
            self.evaluate()
        for name in ("gpu.lock", "paired-development/pairs.lock"):
            with self.subTest(lock=name), (self.root/name).open("r+b") as lock:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(OSError):
                    self.evaluate()
        self.assertFalse((self.root/"requests.txt").exists())
