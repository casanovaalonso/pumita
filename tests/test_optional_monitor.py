"""Legacy process monitoring must not be required by the AMD fit environment."""
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class OptionalMonitor(unittest.TestCase):
    def test_meter_survives_target_exit_and_closes_query(self):
        class Gone(Exception):
            pass

        process = Mock(pid=42)
        process.memory_info.side_effect = [SimpleNamespace(rss=103), SimpleNamespace(rss=32), Gone()]
        monitor = SimpleNamespace(Process=Mock(return_value=process), NoSuchProcess=Gone)
        tools = Path(__file__).resolve().parents[1] / "tools"
        with patch.object(sys, "path", [str(tools), *sys.path]), patch.dict(sys.modules, psutil=monitor):
            import ldlq_bench
            meter = ldlq_bench.Meter(42)
        monitor.Process.assert_called_once_with(42)
        pdh = Mock()

        def open_query(_source, _user, handle):
            handle._obj.value = 123
            return 0

        pdh.PdhOpenQueryW.side_effect = open_query
        pdh.PdhAddEnglishCounterW.return_value = 1
        with patch.object(ldlq_bench.C, "WinDLL", create=True, return_value=pdh), (
            patch.object(meter.stop, "wait", return_value=False)
        ):
            meter.worker()
        self.assertEqual(meter.peak["rss"], 103)
        pdh.PdhCloseQuery.assert_called_once()
        self.assertEqual(pdh.PdhCloseQuery.call_args.args[0].value, 123)

    def test_scoring_imports_without_process_monitor(self):
        tools = Path(__file__).resolve().parents[1] / "tools"
        script = """
import sys
sys.modules["psutil"] = None
sys.path.insert(0, sys.argv[1])
import ldlq_eval
for call in (ldlq_eval.Meter, lambda: ldlq_eval.wait_for_conversion(1)):
    try:
        call()
    except ModuleNotFoundError as e:
        if e.name != 'psutil':
            raise
    else:
        raise AssertionError('missing monitor must fail explicitly')
"""
        result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(tools)],
                                capture_output=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
