import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_panel as panel


class PanelTest(unittest.TestCase):
    def test_run_does_not_read_historical_progress(self):
        with (patch.object(sys, "argv", ["qwen_panel.py", "--run"]),
              patch.object(panel, "digest", return_value=panel.EXPANDED_SHA),
              patch.object(panel, "load_items", return_value=[]),
              patch.object(panel, "MIXED") as mixed,
              patch.object(Path, "read_bytes", autospec=True, return_value=b"") as read,
              patch.object(panel, "check_mixed") as check,
              patch.object(panel, "evaluate") as evaluate,
              patch.object(panel, "compare", return_value={})):
            mixed.exists.return_value = True
            panel.main()
            read.assert_called_once_with(panel.INPUTS)
            check.assert_called_once()
            evaluate.assert_called_once()

    def test_verify_three_way_then_score(self):
        with patch.object(panel, "run") as run, patch.object(Path, "read_bytes", return_value=b'{"decode_tps":10}'):
            panel.evaluate(Path("inputs"), Path("out"), Path("engine"),
                           dict(mixed="test", stq="caldera", h64="uniform"))
            self.assertEqual([c.args[2] for c in run.call_args_list],
                             ["test", "caldera", "uniform"] * 3)
            self.assertEqual([c.kwargs["stop"] for c in run.call_args_list], [3]*3 + [178]*3 + [None]*3)
