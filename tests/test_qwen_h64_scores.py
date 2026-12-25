"""CPU-only checks for fixed-prefix scoring and invalid server results."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_caldera_eval as evaluator
from qwen_caldera_eval import check_scores


class ScoreTests(unittest.TestCase):
    def test_uniform_default_accepts_legacy_and_pumita_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            legacy = work/"Qwen4-35B-A3B-Trellis-H64.basalt"
            renamed = work/"Qwen4-35B-A3B-Pumita-2.25bpw.basalt"
            self.assertEqual(evaluator._uniform_pack(work), legacy)
            renamed.write_bytes(b"new-name")
            self.assertEqual(evaluator._uniform_pack(work), renamed)
            legacy.write_bytes(b"old-name")
            self.assertEqual(evaluator._uniform_pack(work), legacy)
            legacy.unlink()
            self.assertEqual(evaluator._uniform_pack(work), renamed)

    def test_generation_tokenizer_respects_root_and_verifies_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"H64_BF16_ROOT": tmp}):
            path = Path(tmp)/"tokenizer-compat/tokenizer.json"
            path.parent.mkdir()
            path.write_bytes(b"fixture")
            package = MagicMock(__version__="test")
            with patch.dict(sys.modules, {"tokenizers": package}):
                with self.assertRaisesRegex(ValueError, "Unverified"):
                    evaluator.generation_tokenizer()
                package.Tokenizer.from_file.assert_not_called()
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                with patch.object(evaluator, "TOKENIZER_SHA256", digest):
                    _, metadata = evaluator.generation_tokenizer()
                package.Tokenizer.from_file.assert_called_once_with(str(path))
                self.assertEqual(metadata, {"sha256": digest, "version": "test"})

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
            proc.stdin.close.side_effect = BrokenPipeError("cleanup pipe")
            proc.returncode = 1
            with self.assertRaisesRegex(RuntimeError, "before READY"):
                evaluator.run("h64", out, 0, 4, False, monitor=False)
            report = json.loads((out/"run.json").read_bytes())
            self.assertFalse(report["passed"])
            self.assertEqual(report["exit"], 1)
            self.assertIn("before READY", report["error"])
            self.assertEqual(report["error_type"], "RuntimeError")
            self.assertIn("BrokenPipeError", report["cleanup_errors"][0])
            self.assertEqual(report["scores"], [])
            proc.stdin.write.assert_not_called()

    def test_real_unresponsive_child_is_reaped_and_failure_is_recorded(self):
        real_popen = subprocess.Popen
        real_deadline = evaluator.deadline
        for phase in ("READY", "GEN", "QUIT"):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                pack = root/"pack"
                pack.write_bytes(b"pack")
                out = root/"out"
                children = []
                script = "import time; time.sleep(60)"
                if phase != "READY":
                    # Deliberately exceed the one-second protocol deadline during
                    # process startup, to verify startup has an independent budget.
                    script = "import time; time.sleep(1.25); print('READY 512 stop', flush=True); input(); time.sleep(60)"
                def phase_deadline(proc, seconds, current):
                    # Only the READY test should apply the short limit to startup.
                    return real_deadline(proc, 15 if current == "READY" and phase != "READY" else seconds, current)
                def launch(*args, **kwargs):
                    kwargs["cwd"] = root
                    child = real_popen([sys.executable, "-u", "-c", script], **kwargs)
                    children.append(child)
                    return child
                with patch.object(evaluator, "MODELS", {"h64": pack}), \
                        patch.object(evaluator, "digest", return_value=evaluator.EVAL), \
                        patch.object(evaluator, "evaluation_environment", return_value={**os.environ, "HIP_VISIBLE_DEVICES": "0"}), \
                        patch.object(evaluator.np, "fromfile", return_value=evaluator.np.zeros(2048*256, "i")), \
                        patch.object(evaluator.subprocess, "Popen", side_effect=launch), \
                        patch.object(evaluator, "deadline", side_effect=phase_deadline):
                    def scores(*args):
                        (out/"rows.bin").write_bytes(b"scores")
                        return HybridScoreTests.reply()
                    with patch.object(evaluator, "WINDOW_BYTES", 6):
                        # QUIT needs a successful score first; READY and GEN use real pipes.
                        if phase == "QUIT":
                            with patch.object(evaluator, "request", side_effect=scores):
                                with self.assertRaisesRegex(TimeoutError, phase):
                                    evaluator.run("h64", out, 0, 1, False, monitor=False, timeout_s=1)
                        else:
                            with self.assertRaisesRegex(TimeoutError, phase):
                                evaluator.run("h64", out, 0, 1, False, monitor=False, timeout_s=1)
                report = json.loads((out/"run.json").read_bytes())
                self.assertFalse(report["passed"])
                self.assertEqual(report["error_type"], "TimeoutError")
                self.assertIn(phase, report["phase"])
                self.assertIn("timed out after 1s", report["error"])
                self.assertEqual(report["timeout_s"], 1)
                self.assertIsNotNone(children[0].poll())
                self.assertEqual(report["exit"], children[0].returncode)
                self.assertTrue(children[0].stdin.closed)
                self.assertTrue(children[0].stdout.closed)

    def test_invalid_deadline_fails_before_launch(self):
        for timeout in (0, -1, float("nan"), float("inf"), 1e30, True, "1"):
            with self.subTest(timeout=timeout), patch.object(evaluator.subprocess, "Popen") as launch:
                with self.assertRaisesRegex(ValueError, "timeout-s"):
                    evaluator.run("h64", Path("unused"), 0, 1, False, monitor=False, timeout_s=timeout)
                launch.assert_not_called()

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


class HybridScoreTests(unittest.TestCase):
    @staticmethod
    def reply():
        done = "DONE 127 129 759.5 2804.3 length 0 0 0 38931 40640 0 0 0.0 129 0 127".split()
        return dict(protocol=done, prompt=129, generated=127, finish="length", reused=0,
                    tokens=[1]*127, wall_s=0.01)

    def fixture(self, root, *, avx2=True, log=None, ready_context=512):
        import serve_qwen_h64 as serving
        engine, pack, profile = (root/name for name in ("basalt.exe", "pack", "frequency.prof"))
        for path in (engine, pack, profile):
            path.write_bytes(path.name.encode())
        hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in (engine, pack, profile)}
        config = dict(cpu_avx2=avx2, engine_sha256=hashes[engine])
        (root/"h64-config.json").write_text(json.dumps(config))
        self.enterContext(patch.dict(serving.DIGESTS,
                                    {serving.MODEL: hashes[pack], serving.FREQUENCY: hashes[profile]}))
        self.enterContext(patch.object(evaluator, "MODELS", {"h64": pack, "stq": pack}))
        self.enterContext(patch.object(evaluator, "digest", side_effect=lambda path:
                                      evaluator.EVAL if path.name == "eval.i32" else
                                      hashlib.sha256(path.read_bytes()).hexdigest()))
        self.enterContext(patch.object(evaluator, "evaluation_environment",
                                      return_value={"HIP_VISIBLE_DEVICES": "0"}))
        self.enterContext(patch.object(evaluator.np, "fromfile",
                                      return_value=evaluator.np.zeros(2048*256, "i")))
        self.enterContext(patch.object(evaluator, "WINDOW_BYTES", 8))
        decoder = "AVX2" if avx2 else "portable"
        if log is None:
            log = (f"basalt cpu: H64 row decoder: {decoder}\n"
                   "9070 XT / runtime 70253.21\nfrequency.prof: 10240 ranked pairs\n"
                   "pre-filled 8192 of 8192 slots from the profile\n"
                   "token graph hit path: 8192 resident experts, decided on the device\n"
                   "resident RAM mode: experts (page-locked); adaptive swaps off\n")
        proc = MagicMock()
        proc.stdout = iter([f"READY {ready_context} stop\n"])
        proc.returncode = 0
        proc.poll.return_value = 0

        def launch(*args, **kwargs):
            kwargs["stderr"].write(log.encode())
            return proc

        popen = self.enterContext(patch.object(evaluator.subprocess, "Popen", side_effect=launch))
        out = root/"out"

        def request(*args):
            rows = out/"rows.bin"
            with rows.open("ab") as stream:
                stream.write(b"12345678")
            return self.reply()

        self.enterContext(patch.object(evaluator, "request", side_effect=request))
        return out, engine, profile, config, popen

    def test_historical_distribution_gate(self):
        log = ("9070 XT / runtime 70253.21\nfrequency.prof: 10240 ranked pairs\n"
               "pre-filled 10240 of 10240 slots\ntoken graph hit path: 10240 resident experts,\n")
        good = hashlib.sha256(b"12345678"*4).hexdigest()
        for expected in (good, "0"*64):
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as tmp:
                out, engine, profile, _, popen = self.fixture(Path(tmp), log=log, ready_context=1024)
                with patch.object(evaluator, "ENGINE", engine), patch.object(evaluator, "HISTORICAL_ROWS", expected):
                    def run():
                        return evaluator.run("h64", out, 0, 4, False, monitor=False,
                                             profile=profile, max_context=1024, historical_parity=True)
                    if expected == good:
                        self.assertTrue(run()["passed"])
                    else:
                        with self.assertRaisesRegex(ValueError, "Historical score mismatch"):
                            run()
                    report = json.loads((out/"run.json").read_bytes())
                    self.assertEqual(report["passed"], expected == good)
                    self.assertEqual(report["reference_rows_sha256"], expected)
                    self.assertEqual(report["rows_sha256"], good)
                    self.assertIn("--eos-ids", popen.call_args.args[0])

    def test_extended_control_scores(self):
        log = ("9070 XT / runtime 70253.21\nfrequency.prof: 10240 ranked pairs\n"
               "pre-filled 10240 of 10240 slots\ntoken graph hit path: 10240 resident experts,\n")
        good = hashlib.sha256(b"12345678"*64).hexdigest()
        with tempfile.TemporaryDirectory() as tmp:
            out, engine, profile, _, popen = self.fixture(Path(tmp), log=log)
            with patch.object(evaluator, "ENGINE", engine), patch.object(evaluator, "EXTENDED_ROWS", good):
                def run():
                    return evaluator.run("h64", out, 64, 64, False, monitor=False,
                                         profile=profile, historical_parity=True)
                with self.assertRaisesRegex(ValueError, "control profile"):
                    run()
                popen.assert_not_called()
                self.assertFalse(out.exists())
                with patch.dict(evaluator.DIGESTS, {evaluator.CONTROL: evaluator.digest(profile)}):
                    result = run()
                self.assertTrue(result["passed"])
                self.assertEqual(result["reference_rows_sha256"], good)
                self.assertNotIn("--eos-ids", popen.call_args.args[0])

    def test_historical_requires_original_geometry(self):
        for start, count, context in ((1, 4, 1024), (0, 1, 1024), (0, 4, 512), (64, 64, 1024), (63, 64, 512)):
            with self.assertRaisesRegex(ValueError, "Historical parity"):
                evaluator.run("h64", Path("unused"), start, count, False, profile=Path("control"),
                              historical_parity=True, max_context=context)

    def test_hybrid_done_counts_and_timings(self):
        check_scores(self.reply(), hybrid=True)
        for index, value in ((0, "OTHER"), (1, "126"), (2, "128"), (3, "nan"),
                             (4, "inf"), (4, "0"), (9, "-1"), (9, "40640"),
                             (10, "40639"), (10, "40641"), (12, "1"),
                             (13, "0.1"), (13, "nan"), (9, "oops")):
            with self.subTest(index=index, value=value), self.assertRaises(ValueError):
                reply = self.reply()
                reply["protocol"][index] = value
                check_scores(reply, hybrid=True)

    def test_run_both_decoders_records_config_and_every_done(self):
        for avx2 in (False, True):
            with self.subTest(avx2=avx2), tempfile.TemporaryDirectory() as tmp:
                out, engine, profile, config, popen = self.fixture(Path(tmp), avx2=avx2)
                report = evaluator.run("h64", out, 0, 2, False, profile=profile,
                                       monitor=False, engine=engine, slots=8192)
                self.assertTrue(report["passed"])
                self.assertEqual(report["config"], config)
                self.assertEqual(report["decoder"], "AVX2" if avx2 else "portable")
                self.assertEqual(report["done"], [self.reply()["protocol"]]*2)
                self.assertEqual(json.loads((out/"run.json").read_bytes()), report)
                args, kwargs = popen.call_args
                self.assertEqual(args[0][0], str(engine))
                self.assertEqual(kwargs["cwd"], engine.parent)
                self.assertIn("--resident-experts", args[0])
                self.assertEqual(args[0][args[0].index("--expert-cache")+1], "8192")

    def test_rejects_invalid_hybrid_options_before_launch(self):
        variants = [dict(slots=None), dict(slots=0), dict(slots=10240),
                    dict(slots=True), dict(slots=1.5), dict(profile=None), dict(model="stq")]
        for variant in variants:
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as tmp:
                out, engine, profile, _, popen = self.fixture(Path(tmp))
                kwargs = dict(model="h64", folder=out, start=0, count=1, generate=False,
                              profile=profile, monitor=False, engine=engine, slots=8192)
                kwargs.update(variant)
                with self.assertRaises(ValueError):
                    evaluator.run(**kwargs)
                popen.assert_not_called()
                self.assertFalse(out.exists())

    def test_rejects_wrong_build_receipt_or_verified_input(self):
        for invalid in ("bool", "engine", "profile", "pack"):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                out, engine, profile, config, popen = self.fixture(root)
                if invalid == "bool":
                    config["cpu_avx2"] = "false"
                elif invalid == "engine":
                    config["engine_sha256"] = "0"*64
                else:
                    (profile if invalid == "profile" else root/"pack").write_bytes(b"corrupt")
                (root/"h64-config.json").write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    evaluator.run("h64", out, 0, 1, False, profile=profile,
                                  monitor=False, engine=engine, slots=8192)
                popen.assert_not_called()

    def test_rejects_missing_or_wrong_runtime_evidence(self):
        for marker in ("H64 row decoder: AVX2", "resident RAM mode:", "adaptive swaps off",
                       "pre-filled 8192 of 8192 slots from the profile", "(page-locked)",
                       "token graph hit path: 8192 resident experts,"):
            with self.subTest(marker=marker), tempfile.TemporaryDirectory() as tmp:
                log = ("basalt cpu: H64 row decoder: AVX2\n"
                       "9070 XT / runtime 70253.21\nfrequency.prof: 10240 ranked pairs\n"
                       "pre-filled 8192 of 8192 slots from the profile\n"
                       "resident RAM mode: (page-locked); adaptive swaps off\n"
                       "token graph hit path: 8192 resident experts,\n")
                out, engine, profile, _, _ = self.fixture(Path(tmp), log=log.replace(marker, "WRONG"))
                with self.assertRaisesRegex(ValueError, "dispatch or residency"):
                    evaluator.run("h64", out, 0, 1, False, profile=profile,
                                  monitor=False, engine=engine, slots=8192)
                report = json.loads((out/"run.json").read_bytes())
                self.assertFalse(report["passed"])
                self.assertIn("dispatch or residency", report["error"])

    def test_bad_done_keeps_failed_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, engine, profile, _, _ = self.fixture(Path(tmp))
            reply = self.reply()
            reply["protocol"][10] = "1"
            with patch.object(evaluator, "request", return_value=reply):
                with self.assertRaisesRegex(ValueError, "hybrid traffic"):
                    evaluator.run("h64", out, 0, 1, False, profile=profile,
                                  monitor=False, engine=engine, slots=8192)
            report = json.loads((out/"run.json").read_bytes())
            self.assertFalse(report["passed"])
            self.assertEqual(report["done"], [])
            self.assertEqual(report["scores"], [])

    def test_existing_nonhybrid_run_remains_supported(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, engine, _, _, popen = self.fixture(Path(tmp))
            with patch.object(evaluator, "ENGINE", engine):
                report = evaluator.run("h64", out, 0, 1, False, monitor=False)
            self.assertTrue(report["passed"])
            self.assertNotIn("decoder", report)
            self.assertNotIn("done", report)
            args, kwargs = popen.call_args
            self.assertEqual(kwargs["cwd"], evaluator.FORK)
            self.assertNotIn("--resident-experts", args[0])

    def test_rejects_nonboolean_or_missing_config_fields(self):
        for config in ([], {}, {"cpu_avx2": 1}, {"cpu_avx2": 0},
                       {"cpu_avx2": None}, {"cpu_avx2": False}):
            with self.subTest(config=config), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                out, engine, profile, _, popen = self.fixture(root)
                (root/"h64-config.json").write_text(json.dumps(config))
                with self.assertRaises(ValueError):
                    evaluator.run("h64", out, 0, 1, False, profile=profile,
                                  monitor=False, engine=engine, slots=8192)
                popen.assert_not_called()


    def test_selected_context_is_launched_and_scores_are_unchanged(self):
        for context in (512, 1024):
            with self.subTest(context=context), tempfile.TemporaryDirectory() as tmp:
                out, engine, profile, _, popen = self.fixture(Path(tmp), ready_context=context)
                report = evaluator.run("h64", out, 0, 1, False, profile=profile,
                                       monitor=False, engine=engine, slots=8192, max_context=context)
                self.assertTrue(report["passed"])
                argv = popen.call_args.args[0]
                self.assertEqual(argv[argv.index("--max-context")+1], str(context))
                evaluator.request.assert_called_once()
                command = evaluator.request.call_args.args[1]
                self.assertEqual(command, "GEN 1 score=128 score_top=0 ppl_t=16")
                self.assertEqual(len(evaluator.request.call_args.args[2]), 256)

    def test_ready_must_match_selected_context(self):
        for selected, ready in ((512, 1024), (1024, 512)):
            with self.subTest(selected=selected), tempfile.TemporaryDirectory() as tmp:
                out, engine, profile, _, _ = self.fixture(Path(tmp), ready_context=ready)
                with self.assertRaisesRegex(ValueError, "Unexpected server context"):
                    evaluator.run("h64", out, 0, 1, False, profile=profile,
                                  monitor=False, engine=engine, slots=8192, max_context=selected)
                evaluator.request.assert_not_called()
                self.assertFalse(json.loads((out/"run.json").read_bytes())["passed"])

    def test_invalid_context_fails_before_launch(self):
        for context in (0, 513, 2048, True, 512.0, "1024"):
            with self.subTest(context=context), patch.object(evaluator.subprocess, "Popen") as launch:
                with self.assertRaisesRegex(ValueError, "max-context"):
                    evaluator.run("h64", Path("unused"), 0, 1, False,
                                  monitor=False, max_context=context)
                launch.assert_not_called()

    def test_cli_exposes_context_choices_and_rejects_other_values(self):
        command = [sys.executable, "-EBs", str(Path(evaluator.__file__).resolve())]
        help_result = subprocess.run(command + ["--help"], capture_output=True, text=True)
        self.assertEqual(help_result.returncode, 0, help_result.stderr)
        self.assertIn("--max-context {512,1024}", help_result.stdout)
        invalid = subprocess.run(command + ["--model", "h64", "--out", "unused",
                                            "--max-context", "513"],
                                 capture_output=True, text=True)
        self.assertEqual(invalid.returncode, 2)
        self.assertIn("invalid choice", invalid.stderr)
