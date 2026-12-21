"""Synthetic V04 generation audit. No device, model or historical file access."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import test_task_smoke
from evaluation.manifest import file_digest

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
import generation_repetition as audit
sys.path.pop(0)


class GenerationTests(unittest.TestCase):
    def test_exact_suffix(self):
        for ids, expected in [
            ([], (0, 0)), ([2]*15, (0, 0)), ([2]*16, (16, 1)),
            ([3]*511+[4], (0, 0)), (list(range(20))*2, (0, 0)),
            ([9, 8]+[2, 1]*13+[2], (27, 2)), (list(range(37))*3, (111, 37)),
            (list(range(512)), (0, 0)), ([4, 5]*256, (512, 2))]:
            self.assertEqual(audit.periodic_tail(ids), expected)

    def test_sequence_contract(self):
        stats = audit.measure([dict(generated_ids=[1, 2]*256, token_count=512,
                                    stop_reason="length", status="truncated"),
                               dict(generated_ids=[4]*16+[3], token_count=17,
                                    stop_reason="eos", status="incorrect")], 3)
        self.assertEqual((stats["eos"], stats["truncated"]), (1, 1))
        self.assertEqual(stats["periods"], {"1": 1, "2": 1})
        self.assertEqual(stats["periodic_tokens"], 528)
        self.assertEqual(stats["distinct_1"]["min"], 2/512)
        self.assertEqual(stats["distinct_4"]["min"], 2/509)
        for ids in ([3, 5], [7, 3], [3]*512, [1]*511, [1]*513, [True]*512, [151936]*512):
            with self.assertRaises(ValueError):
                audit.measure([dict(generated_ids=ids, token_count=len(ids), stop_reason="length",
                                    status="truncated")], 3)

    def test_internal_repeat_requires_disjoint_spans(self):
        tile = list(range(32))
        for ids, expected in [(tile + [50] + tile + [80], True),
                              (tile + tile[:31] + [80], False), ([2]*63+[80], False)]:
            row = dict(generated_ids=ids+[300], token_count=len(ids)+1,
                       stop_reason="eos", status="incorrect")
            stats = audit.measure([row], 300)
            self.assertEqual(stats["periodic"], 0)
            self.assertEqual(stats["nonperiodic_with_disjoint_repeat_32"], int(expected))

    def test_pinned_smoke_tree(self):
        fixture = test_task_smoke.TaskSmokeTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        for suite, arms in (("v04-es-21", ["a0"]), ("v04-smoke-21", ["a0", "bf16"])):
            folder = fixture.root/suite
            audit.smoke.run(folder, arms, local_es=len(arms)==1)
            with patch.dict(audit.PINS, {suite: file_digest(folder/"comparison.json")}):
                result = audit.inspect(folder)
                self.assertEqual(result["observations"], 100 if len(arms)==1 else 40)
                self.assertEqual(result["unique_model_prompts"], result["observations"]//2)
                self.assertEqual(result["order_changes"], 0)
                raw = json.dumps(result)
                for forbidden in ("generated_ids", "####", "LUNES", "es-fmt-01", "prediction"):
                    self.assertNotIn(forbidden, raw)
                path = folder/"a0-forward"/"output.bin"
                path.write_bytes(path.read_bytes()+b"x")
                with self.assertRaises(ValueError):
                    audit.inspect(folder)
            with self.assertRaises(ValueError):
                audit.inspect(folder)

    def test_reject_other_path(self):
        with self.assertRaises(ValueError):
            audit.inspect(Path("other"))
