"""CPU tests for the Qwen4 speculative decode timing protocol."""
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/trellis_hip"))
import qwen_spec_abba as bench


class SpecTests(unittest.TestCase):
    def replay(self, data, spec=8):
        header = (f"INFO quant=X expert_slots=10240 spill_experts=0 spec={spec or 1} "
                  "vram_free_mib=512\nREADY 1024 stop\n").encode()
        proc = Mock(stdin=BytesIO(), stdout=BytesIO(header + data))
        proc.wait.return_value = 0
        rows = [dict(length=2, name=name, prompt=[3] * 128) for name in ("warm", "a", "b")]
        with patch.object(bench, "cases", return_value=rows):
            return bench.panel(proc, BytesIO(), "X", spec)

    plain = b"T 0\nT 42\nDONE 2 128 10 5 length 0 0 0 0 0 0 0 0.0 128 0 2\n"
    drafted = b"T 0\nT 42\nDONE 2 128 10 5 length 1 1 0 0 0 0 0 0.0 128 0 1\n"

    def test_pool_excludes_warmup_and_uses_total_time(self):
        r = self.replay(self.plain + self.drafted + self.drafted.replace(b"10 5", b"10 15"))
        self.assertEqual((r["tokens"], r["decode_tps"], r["including_prefill_tps"]), (4, 200, 100))
        self.assertEqual(self.replay(self.plain * 3, 0)["decode_tps"], 400)

    def test_reject_inactive_speculation_and_invalid_replies(self):
        with self.assertRaises(ValueError):
            self.replay(self.drafted + self.plain * 2)
        with self.assertRaises(ValueError):
            self.replay(self.drafted * 3, 0)
        for bad in (b"T 0\nT 0\n", b"T 0\n", b"T 0\nT 248320\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.replay(self.drafted.replace(b"T 0\nT 42\n", bad) + self.drafted * 2)
        for bad in (b"10 nan", b"10 0", b"10 inf"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.replay(self.drafted.replace(b"10 5", bad) + self.drafted * 2)
