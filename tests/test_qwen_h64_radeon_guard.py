"""CPU-only checks. Never load HIP or ADL. The process test runs sleeping Python children."""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_hip_identity as identity

WINDOWS = sys.platform == "win32" and sys.maxsize > 2**32 and sys.implementation.name == "cpython"
if WINDOWS:
    import _winapi
    import qwen_radeon_guard as guard

PCI = "0000:03:00.0"
RX = [identity.MODEL, PCI]
IGPU = ["AMD Radeon Graphics", "0000:0f:00.0"]


class PhysicalDeviceTests(unittest.TestCase):
    def setUp(self):
        self.env = {"HIP_PATH": "sdk", "HIP_VISIBLE_DEVICES": "1"}
        self.enterContext(patch.object(subprocess, "CREATE_NO_WINDOW", 0, create=True))
        self.run = self.enterContext(patch.object(subprocess, "check_output"))

    def test_mask_matches_physical_device(self):
        self.run.side_effect = [json.dumps([IGPU, RX]), json.dumps([RX]), json.dumps([RX])]
        self.assertEqual(identity.selected_pci(1, self.env), PCI)
        first, second, child = self.run.call_args_list
        self.assertEqual(first.kwargs["env"], {"HIP_PATH": "sdk"})
        self.assertEqual(second.kwargs["env"]["HIP_VISIBLE_DEVICES"], "1")
        self.assertEqual(child.kwargs["env"], dict(self.env, CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID"))
        self.assertEqual(self.env["HIP_VISIBLE_DEVICES"], "1")
        self.assertTrue(first.kwargs["timeout"] > 0)

    def test_mismatch_in_engine_environment(self):
        self.run.side_effect = [json.dumps([IGPU, RX]), json.dumps([RX]), json.dumps([IGPU])]
        with self.assertRaisesRegex(RuntimeError, "Engine and server"):
            identity.selected_pci(1, self.env)

    def test_bad_mask_or_ordinal_never_runs_probe(self):
        for key in ("CUDA_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL",
                    "HIP_VISIBLE_DEVICES", "hip_visible_devices"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                identity.selected_pci(1, {**self.env, key: "0"})
        for ordinal in (-1, 2**40, True):
            with self.assertRaises(ValueError):
                identity.selected_pci(ordinal, {"HIP_VISIBLE_DEVICES": str(ordinal)})
        self.run.assert_not_called()

    def test_ambiguous_or_mismatched_address_model_or_mask(self):
        for physical, visible in (
            ([], []), ([RX], [RX]), ([RX, IGPU], [IGPU]), ([RX, RX], [RX]),
            ([IGPU, RX], [IGPU]), ([IGPU, RX], [IGPU, RX]),
            ([IGPU, RX], [[RX[0], "0000:03:00.1"]]),
            ([[RX[0], "0001:03:00.0"], RX], [RX]),
            ([IGPU, [RX[0] + "X", PCI]], [RX]),
            *[([IGPU, [RX[0], addr]], [RX]) for addr in
              ("03:00.0", "0001:03:00.0", "0000:03:20.0", "0000:03:00.8", None)],
        ):
            with self.subTest(physical=physical, visible=visible), self.assertRaises(RuntimeError):
                self.run.side_effect = [json.dumps(physical), json.dumps(visible)]
                identity.selected_pci(1, self.env)

    def test_failed_runtime_queries_and_timeout(self):
        hip = Mock()
        hip.hipGetDeviceCount.return_value = 1
        with self.assertRaises(RuntimeError):
            identity._inventory(hip)
        hip.hipGetDeviceCount.side_effect = lambda out: setattr(out._obj, "value", 1) or 0
        hip.hipDeviceGetName.return_value = 0
        hip.hipDeviceGetPCIBusId.return_value = 1
        with self.assertRaises(RuntimeError):
            identity._inventory(hip)
        self.run.side_effect = subprocess.TimeoutExpired("probe", 30)
        with self.assertRaises(RuntimeError):
            identity.selected_pci(1, self.env)


@unittest.skipUnless(WINDOWS, "Windows x64 guard")
class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(guard, "selected_pci", return_value=PCI))
        self.enterContext(patch("builtins.print"))
        self.adl = self.enterContext(patch.object(guard.c, "WinDLL")).return_value
        self.adl.ADL2_Main_Control_Create.return_value = 0
        self.adl.ADL2_Adapter_NumberOfAdapters_Get.side_effect = (
            lambda ctx, out: setattr(out._obj, "value", len(self.rows)) or 0)

        def adapters(ctx, data, size):
            self.assertEqual(size, len(self.rows) * 1572)
            for i, row in enumerate(self.rows):
                data[i] = row
            return 0

        self.adl.ADL2_Adapter_AdapterInfo_Get.side_effect = adapters
        self.rows = [guard.AdapterInfo(index=i, bus=3 if i >= 5 else 15, vendor=1002, present=1,
                                       exist=1, name=(RX if i >= 5 else IGPU)[0].encode("ascii"))
                     for i in reversed(range(10))]
        self.values = {8: 31, 73: 22, 19: 9, 27: 53}

        def sensors(ctx, index, out):
            self.assertGreaterEqual(index, 5)
            for k, v in self.values.items():
                out._obj.sensors[k] = guard.Sensor(1, v)
            return 0

        self.query = self.adl.ADL2_New_QueryPMLogData_Get
        self.query.side_effect = sensors
        self.vram = self.adl.ADL2_Adapter_DedicatedVRAMUsage_Get
        self.vram.side_effect = lambda ctx, index, out: setattr(out._obj, "value", 456) or 0

        def memory(out, size):
            p = out._obj
            p.page, p.total, p.avail, p.commit, p.limit = 4096, 8192, 2048, 1024, 4096
            return 1

        self.perf = self.enterContext(patch.object(guard, "PERF")).GetPerformanceInfo
        self.perf.side_effect = memory
        self.disk = self.enterContext(patch.object(guard.shutil, "disk_usage"))
        self.disk.return_value.free = 8192 << 20

    def test_many_outputs_one_board_stable_index_no_fallback_on_loss(self):
        with guard.telemetry(["C"], 1, {}) as sample:
            self.assertEqual(sample(), guard.Sample(12, 8, 8192, 456, 9, 53))
            del self.values[73]
            with self.assertRaisesRegex(RuntimeError, "Lost AMD"):
                sample()
        self.assertEqual([x.args[1] for x in self.query.call_args_list], [5, 5, 5])
        self.adl.ADL2_Main_Control_Destroy.assert_called_once()

    def test_skip_output_without_vram_then_fail_if_it_is_lost(self):
        valid = self.vram.side_effect
        self.vram.side_effect = lambda ctx, i, out: 1 if i == 5 else valid(ctx, i, out)
        with guard.telemetry(["C"], 1, {}) as sample:
            self.vram.side_effect = None
            self.vram.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "Lost AMD"):
                sample()
        self.assertEqual([x.args[1] for x in self.vram.call_args_list], [5, 6, 6])

    def test_mismatches_and_ambiguous_index(self):
        original = self.rows[0]
        for key, value in (("bus", 15), ("device", 1), ("function", 1), ("vendor", 0),
                           ("name", b"AMD Radeon RX 9070"), ("present", 0), ("exist", 0)):
            self.rows = [guard.AdapterInfo.from_buffer_copy(original)]
            setattr(self.rows[0], key, value)
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                with guard.telemetry(["C"], 1, {}):
                    self.fail("admitted a mismatched ADL adapter")
        self.rows = [original, guard.AdapterInfo(index=9, bus=1)]
        with self.assertRaisesRegex(RuntimeError, "Ambiguous"):
            with guard.telemetry(["C"], 1, {}):
                self.fail("admitted an ambiguous ADL index")
        self.query.assert_not_called()

    def test_invalid_or_failed_counters(self):
        with guard.telemetry(["C"], 1, {}) as sample:
            for key, value in ((19, -1), (19, 101), (27, 0), (27, 151)):
                with patch.dict(self.values, {key: value}), self.assertRaises(RuntimeError):
                    sample()
            self.disk.side_effect = OSError("disconnected")
            with self.assertRaises(OSError):
                sample()
            self.disk.side_effect = None
            self.vram.side_effect = None
            self.vram.return_value = 0  # Successful call with missing output.
            with self.assertRaisesRegex(RuntimeError, "Invalid AMD"):
                sample()
            self.perf.side_effect = None
            self.perf.return_value = 1
            with self.assertRaisesRegex(RuntimeError, "memory counters"):
                sample()
            self.perf.return_value = 0
            with self.assertRaises(OSError):
                sample()


@unittest.skipUnless(WINDOWS, "Windows x64 guard")
class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.safe = guard.Sample(23552, 8192, 20480, 3499, 24, 105)

    def test_admission_boundaries_and_busy_process(self):
        self.enterContext(patch.object(guard.time, "sleep"))
        listing = self.enterContext(patch.object(guard.subprocess, "check_output",
                                                  return_value=b'"python.exe","123"'))
        for key, value in dict(commit_free=23551, ram_free=8191, disk_free=20479,
                               vram_used=3500, load_pct=25, hotspot_c=106).items():
            samples = Mock(side_effect=[self.safe] * 3 + [replace(self.safe, **{key: value})])
            with self.subTest(key=key), self.assertRaisesRegex(RuntimeError, "headroom"):
                guard.admit(samples, 23552, 8192, 3500)
        listing.assert_not_called()
        guard.admit(lambda: self.safe, 23552, 8192, 3500)
        for output in (b"", b'"BASALT.EXE","123"', b'"python.exe","123"\n"basalt.exe",??'):
            listing.return_value = output
            with self.assertRaises(RuntimeError):
                guard.admit(lambda: self.safe, 23552, 8192, 3500)

    def test_monitor_failure_and_thresholds_kill_assigned_job(self):
        kernel = self.enterContext(patch.object(guard, "KERNEL"))
        api = self.enterContext(patch.object(guard, "_winapi"))
        api.CreateProcess.return_value = (10, 11, 12, 13)
        api.WAIT_TIMEOUT, api.WAIT_OBJECT_0 = 258, 0
        api.WaitForSingleObject.return_value = api.WAIT_TIMEOUT
        kernel.ResumeThread.return_value = 1
        for events in ([RuntimeError("Lost telemetry")], [replace(self.safe, commit_free=3583)],
                       [replace(self.safe, disk_free=8191)], [replace(self.safe, hotspot_c=106)],
                       [replace(self.safe, ram_free=511)] * 4):
            kernel.reset_mock()
            api.reset_mock()
            sample = Mock(side_effect=events)
            with self.subTest(events=events), self.assertRaises(RuntimeError):
                guard.supervise(7, sample, [], ".", {})
            self.assertEqual(sample.call_count, len(events))
            kernel.TerminateJobObject.assert_called_once_with(7, 1)
            kernel.CloseHandle.assert_not_called()
            self.assertEqual(api.CloseHandle.call_args_list, [call(11), call(10)])

        kernel.reset_mock()
        kernel.AssignProcessToJobObject.return_value = 0
        with self.assertRaises(OSError):
            guard.supervise(7, sample, [], ".", {})
        kernel.ResumeThread.assert_not_called()
        kernel.TerminateJobObject.assert_not_called()
        api.TerminateProcess.assert_called_once_with(10, 1)

    def test_real_windows_job_stops_descendants_on_interrupt(self):
        # Isolate the test from any concurrent launcher. A venv may add its own
        # redirectors, so the two actual Python processes report their own PIDs.
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(guard, "JOB_NAME", "Local\\" + root.name))
        package = root / "serve"
        package.mkdir()
        (package / "__init__.py").touch()
        (package / "server.py").write_text(
            "import os, subprocess, sys, time\n"
            "subprocess.Popen([sys.executable, '-S', '-B', 'child.py', str(os.getpid())])\n"
            "time.sleep(30)\n")
        (root / "child.py").write_text(
            "import os, sys, time\n"
            "from pathlib import Path\n"
            "Path('pids.tmp').write_text(sys.argv[1] + ' ' + str(os.getpid()))\n"
            "Path('pids.tmp').rename('pids')\n"
            "time.sleep(30)\n")
        handles = []
        deadline = time.monotonic() + 10

        def interrupt():
            self.assertLess(time.monotonic(), deadline)
            if not (root / "pids").is_file():
                return self.safe
            for pid in (root / "pids").read_text().split():
                h = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, int(pid))
                self.addCleanup(_winapi.CloseHandle, h)
                self.assertEqual(_winapi.WaitForSingleObject(h, 0), _winapi.WAIT_TIMEOUT)
                handles.append(h)
            raise KeyboardInterrupt

        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        with guard.exclusive_job() as job:
            with self.assertRaisesRegex(RuntimeError, "already running"), guard.exclusive_job():
                self.fail("duplicate Job")
            with self.assertRaises(KeyboardInterrupt):
                guard.supervise(job, interrupt, [], root, env)
            self.assertEqual(len(handles), 2)
            for h in handles:
                self.assertEqual(_winapi.WaitForSingleObject(h, 5000), _winapi.WAIT_OBJECT_0)
        (package / "server.py").write_text("raise SystemExit(17)\n")
        with guard.exclusive_job() as job:
            self.assertEqual(guard.supervise(job, lambda: self.safe, [], root, env), 17)
