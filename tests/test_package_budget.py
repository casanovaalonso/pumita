import os
from pathlib import Path
import sys
import tempfile
import unittest

from tools.bench_package import LIMITS, audit_package, measure, pid_usage


class PackageBudget(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "portable core ú á"
        self.root.mkdir()
        (self.root / "app.exe").write_bytes(b"123")
        self.trace = dict(zip_bytes=10, private_bytes=20, gpu_local_bytes=30,
                          gpu_shared_delta_bytes=40, surviving_children=[],
                          modules=[str(self.root / "app.exe")], exit_code=0)

    def test_hidden_runtime(self):
        self.trace["modules"].append(str(self.root.parent / "build" / "hidden.dll"))
        report = audit_package(self.root, self.trace, LIMITS)
        self.assertIn("external_modules", report.failures)

    def test_budget_boundaries(self):
        for key, limit in LIMITS.items():
            with self.subTest(key=key):
                trace = dict(self.trace)
                if key == "installed_bytes":
                    limits = dict(LIMITS, installed_bytes=3)
                    self.assertFalse(audit_package(self.root, trace, limits).failures)
                    (self.root / "extra").write_bytes(b"x")
                else:
                    limits = LIMITS
                    trace[key] = limit
                    self.assertFalse(audit_package(self.root, trace, limits).failures)
                    trace[key] += 1
                self.assertIn(key, audit_package(self.root, trace, limits).failures)

    def test_orphan(self):
        self.trace["surviving_children"] = [42]
        self.assertIn("surviving_children", audit_package(self.root, self.trace, LIMITS).failures)

    def test_unknown_is_not_zero(self):
        self.trace["gpu_local_bytes"] = None
        report = audit_package(self.root, self.trace, LIMITS)
        self.assertIn("gpu_local_bytes", report.pending)
        self.assertFalse(report.certified)

    def test_sparse_counter_and_partial_modules(self):
        samples = [dict(t_ms=10+30*i, private=1, working_set=3, available=4,
                        Shared=0, Dedicated=1, modules_ok=True) for i in range(18)]
        samples[1]["Local"] = 17
        samples[3]["modules_ok"] = False
        self.trace.update(gpu_requested=True, gpu_local_bytes=17, samples=samples,
                          observed_s=.538, max_gap_ms=30,
                          errors=["module snapshot: [WinError 299] partial copy"])
        report = audit_package(self.root, self.trace)
        for key in ("sampling_100ms", "gpu_local_bytes", "modules"):
            self.assertIn(key, report.pending)
        self.assertEqual(report.coverage["Local"]["valid"], 1)
        self.assertEqual(report.coverage["Local"]["max_gap_ms"], 498)
        self.assertEqual(report.coverage["Shared"]["valid"], 18)
        self.assertEqual(report.coverage["modules_ok"]["valid"], 17)
        self.assertEqual(report.coverage["modules_ok"]["max_gap_ms"], 60)

    def test_pdh_pid_filter(self):
        rows = [("pid_11_luid_a", 0, 300), ("pid_1_luid_b", 1, 21), ("pid_1_luid_c", 0, 5)]
        self.assertEqual(pid_usage(rows, 1), 26)
        self.assertIsNone(pid_usage(rows, 2))
        self.assertIsNone(pid_usage(rows + [("pid_1_luid_d", 4, 12)], 1))

    @unittest.skipUnless(os.name == "nt", "Windows process counters")
    def test_denied_pdh_counter_is_not_silent(self):
        from unittest.mock import patch, MagicMock
        from tools.bench_package import GpuCounters
        api = MagicMock()
        api.PdhOpenQueryW.return_value = 0
        api.PdhAddEnglishCounterW.side_effect = [-1073738808, 0, 0]  # 0xc0000bc8
        with patch("ctypes.WinDLL", return_value=api):
            meter = GpuCounters()
            try:
                self.assertEqual(list(meter.counters), ["Dedicated", "Shared"])
                self.assertIn("PdhAddEnglishCounterW Local: 0xc0000bc8", meter.errors)
            finally:
                meter.close()
        api.PdhCloseQuery.assert_called_once()

    @unittest.skipUnless(os.name == "nt", "Windows process counters")
    def test_cpu_process(self):
        command = [sys._base_executable, "-B", "-I", "-c",
                   "import time; data = bytearray(4194304); time.sleep(.25); raise SystemExit(7)"]
        trace = measure(command, self.root, interval_ms=25, gpu=False)
        self.assertEqual(trace["exit_code"], 7)
        self.assertGreater(trace["elapsed_s"], .2)
        self.assertGreater(trace["private_bytes"], 4194304)
        self.assertGreater(trace["working_set_bytes"], 4194304)
        self.assertGreater(trace["min_available_bytes"], 0)
        self.assertGreater(trace["max_gap_ms"], 0)
        self.assertGreater(len(trace["samples"]), 1)
        self.assertTrue(any(Path(m).name.lower() == "python.exe" for m in trace["modules"]))
        self.assertIsNone(trace["gpu_shared_delta_bytes"])

    @unittest.skipUnless(os.name == "nt", "Windows process counters")
    def test_local_and_dedicated_are_separate(self):
        from unittest.mock import patch
        with patch("tools.bench_package.GpuCounters") as meter:
            meter.return_value.sample.return_value = {"Local": 11, "Dedicated": 22, "Shared": 33}
            trace = measure([sys._base_executable, "-B", "-I", "-c", "import time; time.sleep(.15)"],
                            self.root, interval_ms=25)
        self.assertEqual(trace["gpu_local_bytes"], 11)
        self.assertEqual(trace["gpu_dedicated_pid_bytes"], 22)
        self.assertEqual(trace["gpu_shared_pid_bytes"], 33)
        self.assertIsNone(trace["gpu_shared_delta_bytes"])

    @unittest.skipUnless(os.name == "nt", "Windows executable")
    def test_cli_no_overwrite(self):
        import json
        import shutil
        import subprocess
        source = Path(os.environ["SystemRoot"]) / "System32/cmd.exe"
        shutil.copyfile(source, self.root / "sample.exe")
        out = self.root.parent / "trace.json"
        stream = self.root.parent / "samples.jsonl"
        probe = Path(__file__).resolve().parents[1] / "tools/bench_package.py"
        command = [sys.executable, "-B", probe, "--root", self.root, "--cwd", self.root.parent,
                   "--out", out, "--samples-out", stream, "--no-gpu", "--",
                   "sample.exe", "/d", "/c", "exit 7"]
        run = subprocess.run(command, capture_output=True)
        self.assertEqual(run.returncode, 7, run.stderr)
        original = out.read_bytes()
        self.assertEqual(json.loads(original)["exit_code"], 7)
        events = [json.loads(line) for line in stream.read_text().splitlines()]
        self.assertEqual(events[0]["event"], "start")
        self.assertEqual(events[-1]["event"], "exit")
        self.assertTrue(all(e["pid"] == json.loads(original)["pid"] for e in events))
        self.assertGreater(events[-1]["t_ms"], 0)
        before = stream.read_bytes()
        command[command.index(out)] = self.root.parent / "second.json"
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
        self.assertEqual(stream.read_bytes(), before)
        command[command.index(stream)] = self.root.parent / "second.jsonl"
        command[command.index(self.root.parent / "second.json")] = out
        self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
        self.assertEqual(out.read_bytes(), original)

    @unittest.skipUnless(os.name == "nt", "Windows process counters")
    def test_live_jsonl_is_readable_before_exit(self):
        import json
        from concurrent.futures import ThreadPoolExecutor
        import time

        live = self.root.parent / "live.jsonl"
        # This synthetic child exits on its own even if the assertion fails.
        code = ("import pathlib,time\n"
                "for i in range(150):\n"
                "    if pathlib.Path('ready').exists(): break\n"
                "    time.sleep(.02)")
        command = [sys._base_executable, "-B", "-I", "-c", code]
        with live.open("x", encoding="utf-8") as output, ThreadPoolExecutor(1) as pool:
            result = pool.submit(measure, command, self.root, 25, False, output)
            try:
                with live.open(encoding="utf-8") as reader:
                    while not result.done():
                        line = reader.readline()
                        if line and json.loads(line)["event"] == "sample":
                            break
                        time.sleep(.01)
                    else:
                        self.fail("no sample before exit")
                event = json.loads(line)
                self.assertGreater(event["t_ms"], 0)
                self.assertFalse(result.done())
            finally:
                (self.root / "ready").touch()
            self.assertEqual(result.result()["pid"], event["pid"])


@unittest.skipUnless(os.name == "nt", "Windows job objects")
class PackageJob(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.python = [sys._base_executable, "-B", "-I", "-c"]

    def assert_gone(self, pid):
        import _winapi as win
        try:
            handle = win.OpenProcess(0x100000, False, pid)  # SYNCHRONIZE
        except OSError as error:
            if error.winerror != 87:  # no process with this ID
                raise
            return
        try:
            self.assertEqual(win.WaitForSingleObject(handle, 0), win.WAIT_OBJECT_0)
        finally:
            win.CloseHandle(handle)

    def test_converter_timeout(self):
        import io
        import json
        events = io.StringIO()
        trace = measure(self.python + ["import time; time.sleep(8)"], self.root,
                        gpu=False, timeout_s=.4, samples_out=events)
        self.assertTrue(trace["timed_out"])
        self.assertIn("timeout", audit_package(self.root, trace).failures)
        self.assertLess(trace["observed_s"], 6)
        self.assertTrue(trace["samples"])
        self.assertEqual(trace["job_active_after_cleanup"], 0)
        self.assert_gone(trace["pid"])
        self.assertTrue(json.loads(events.getvalue().splitlines()[-1])["timed_out"])

    def test_hanging_child(self):
        # The child has a finite fallback lifespan even if the probe regresses.
        child = self.python + ["import time; time.sleep(8)"]
        code = ("import pathlib, subprocess\n"
                f"p = subprocess.Popen({child!r})\n"
                "pathlib.Path('child').write_text(str(p.pid))")
        trace = measure(self.python + [code], self.root, gpu=False, timeout_s=4)
        pid = int((self.root / "child").read_text())
        self.assertEqual(trace["exit_code"], 0)
        self.assertIn(pid, trace["surviving_children"])
        self.assertEqual(trace["job_active_after_cleanup"], 0)
        self.assert_gone(pid)
        self.assertIn("surviving_children", audit_package(self.root, trace).failures)

    def test_short_lived_child_counts_even_between_samples(self):
        code = f"import subprocess; subprocess.run({self.python + ['pass']!r}, check=True)"
        trace = measure(self.python + [code], self.root, interval_ms=100, gpu=False, timeout_s=5)
        self.assertEqual(trace["job_total_processes"], 2)
        self.assertEqual(trace["surviving_children"], [])
        self.assertIn("unmeasured_children", audit_package(self.root, trace).failures)

    def test_launcher_failure_preserves_trace(self):
        import ctypes
        import json
        import subprocess
        (self.root / "broken.exe").write_bytes(b"bad")
        out = self.root.parent / (self.root.name + ".json")
        self.addCleanup(out.unlink, missing_ok=True)
        probe = Path(__file__).resolve().parents[1] / "tools/bench_package.py"
        # Inherit a noninteractive loader error policy in the probe. An invalid
        # executable can otherwise leave a modal Windows dialog open in CI.
        kernel = ctypes.WinDLL("kernel32")
        previous = kernel.SetErrorMode(kernel.GetErrorMode() | 0x8001)
        try:
            run = subprocess.run([sys.executable, "-B", probe, "--root", self.root,
                                  "--cwd", self.root, "--no-gpu", "--out", out,
                                  "--", "broken.exe"], capture_output=True, timeout=30)
        finally:
            kernel.SetErrorMode(previous)
        self.assertNotEqual(run.returncode, 0)
        trace = json.loads(out.read_bytes())
        self.assertTrue(trace["errors"])
        self.assertIn("probe_error", trace["budget"]["failures"])

    def test_cli_timeout_reaps_descendants_and_keeps_stdout(self):
        import json
        import shutil
        import subprocess
        install = self.root / "install"
        install.mkdir()
        shutil.copyfile(Path(os.environ["SystemRoot"]) / "System32/cmd.exe", install / "sample.exe")
        out = self.root / "trace.json"
        probe = Path(__file__).resolve().parents[1] / "tools/bench_package.py"
        (self.root / "wait.cmd").write_text(
            '@echo STARTED\n@"%BENCH_TEST_PYTHON%" -I -B -c "import time; time.sleep(8)"\n')
        run = subprocess.run([sys.executable, "-B", probe, "--root", install,
                              "--cwd", self.root, "--no-gpu", "--out", out,
                              "--timeout-s", "1.5", "--", "sample.exe", "/d", "/c", "wait.cmd"],
                             env=dict(os.environ, BENCH_TEST_PYTHON=sys._base_executable),
                             capture_output=True)
        self.assertEqual(run.returncode, 124, run.stderr)
        self.assertIn(b"STARTED", run.stdout)
        trace = json.loads(out.read_bytes())
        self.assertIn("timeout", trace["budget"]["failures"])
        self.assertGreater(trace["job_total_processes"], 1)
        self.assertTrue(trace["surviving_children"])
        self.assertEqual(trace["job_active_after_cleanup"], 0)
        for pid in trace["surviving_children"]:
            self.assert_gone(pid)

    def test_slow_counter_does_not_extend_converter_lifetime(self):
        import time
        from unittest.mock import patch
        with patch("tools.bench_package.GpuCounters") as meter:
            def slow(pid):
                time.sleep(1.2)
                return {}
            meter.return_value.sample.side_effect = slow
            trace = measure(self.python + ["import time; time.sleep(8)"], self.root,
                            timeout_s=.3)
        self.assertTrue(trace["timed_out"])
        self.assertLess(trace["elapsed_s"], 1)
        self.assertEqual(trace["job_active_after_cleanup"], 0)

    def test_deadline_reaps_child_after_root_exit_during_slow_sample(self):
        import time
        from unittest.mock import patch
        child = self.python + ["import pathlib,time; time.sleep(.95); "
                               "pathlib.Path('late').touch(); time.sleep(4)"]
        code = ("import pathlib,subprocess\n"
                f"p = subprocess.Popen({child!r})\n"
                "pathlib.Path('child').write_text(str(p.pid))")
        with patch("tools.bench_package.GpuCounters") as meter:
            def slow(pid):
                time.sleep(1.7)
                return {}
            meter.return_value.sample.side_effect = slow
            trace = measure(self.python + [code], self.root, timeout_s=.55)
        self.assertEqual(trace["exit_code"], 0)
        self.assertLess(trace["elapsed_s"], .55)
        pid = int((self.root / "child").read_text())
        self.assertFalse((self.root / "late").exists())
        self.assertTrue(trace["timed_out"])
        self.assertIn(pid, trace["surviving_children"])
        self.assertEqual(trace["job_active_after_cleanup"], 0)
        self.assert_gone(pid)

    def test_child_signaled_when_measure_returns(self):
        child = self.python + ["import time; time.sleep(2)"]
        code = f"import subprocess; subprocess.Popen({child!r})"
        for attempt in range(5):
            with self.subTest(attempt=attempt):
                trace = measure(self.python + [code], self.root, gpu=False, timeout_s=5)
                self.assertEqual(len(trace["surviving_children"]), 1)
                self.assert_gone(trace["surviving_children"][0])
                self.assertEqual(trace["job_active_after_cleanup"], 0)
                self.assertFalse(trace["probe_error"])
