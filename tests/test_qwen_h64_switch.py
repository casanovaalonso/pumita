"""An H64 engine change requires exact score and token identity, speed and preserved history."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments/trellis_hip"))
from qwen_h64_switch import decision, segment_identity
import qwen_caldera_pairs as pairs


class SwitchTests(unittest.TestCase):
    def setUp(self):
        self.runs = [dict(engine_sha256=engine, rows="c"*64, tokens="d"*64,
                          decode_ms=ms, score_s=ms/1000)
                     for engine, ms in zip(("a"*64, "b"*64, "b"*64, "a"*64), (100, 80, 90, 110))]

    def test_exact_faster(self):
        self.assertTrue(decision(self.runs)["accepted"])

    def test_fail_closed(self):
        for key, value in (("rows", "e"*64), ("tokens", "e"*64), ("engine_sha256", "a"*64),
                           ("decode_ms", 170), ("score_s", .2), ("score_s", float("nan"))):
            with self.subTest(key=key):
                runs = deepcopy(self.runs)
                runs[1][key] = value
                self.assertFalse(decision(runs)["accepted"])
        self.assertFalse(decision(self.runs[:3])["accepted"])

    def test_prefix_stays_identical(self):
        original = {"engine": "a"*64, "readers": {"eval": "d"*64}}
        switch = dict(start=1344, control="a"*64, candidate="b"*64, receipt="e"*64)
        self.assertEqual(segment_identity(original, switch, 1280), original)
        changed = segment_identity(original, switch, 1344)
        self.assertEqual(changed["engine"], original["engine"])
        self.assertEqual(changed["h64_engine"], "b"*64)
        self.assertEqual(changed["transition"], "e"*64)
        self.assertNotIn("h64_engine", original)
        self.assertEqual(segment_identity(original, None, 1344), original)
        with self.assertRaises(ValueError):
            segment_identity(original, dict(switch, control="x"*64), 1344)

    def test_only_h64_changes_at_boundary(self):
        switch = dict(start=1344, path=Path("receipt.json"), receipt="e"*64, candidate="b"*64)
        with tempfile.TemporaryDirectory() as tmp, patch.object(pairs, "WINDOW_BYTES", 1), \
                patch.object(pairs.subprocess, "run") as call:
            base = Path(tmp)
            for name in ("stq", "h64"):
                (base/name).mkdir()
                (base/name/"rows.bin").write_bytes(bytes(64))
                (base/name/"run.json").write_text(json.dumps({"engine_sha256": "b"*64}))
            for name, pos, special in (("stq",1344,False), ("h64",1280,False), ("h64",1344,True)):
                pairs.execute(name, base, pos, switch)
                self.assertEqual("--transition" in call.call_args.args[0], special)
            (base/"h64"/"run.json").write_text(json.dumps({"engine_sha256":"a"*64}))
            with self.assertRaises(ValueError):
                pairs.execute("h64", base, 1344, switch)

    def test_requires_exact_intermediate_and_output(self):
        from qwen_h64_switch import direct_parity
        log = ("variant=1 vs=old_gpu stage=SwiGLU nonfinite=0 bit_diffs=0 tol_misses=0\n"
               "variant=1 vs=old_gpu stage=down nonfinite=0 bit_diffs=0 tol_misses=0\n"
               "variant=1 name=direct route_padding_bitwise=1 strict_cpu=1 strict_old=1\n")
        self.assertTrue(direct_parity(log))
        for key in ("bit_diffs=0", "stage=SwiGLU", "stage=down", "strict_cpu=1", "route_padding_bitwise=1"):
            self.assertFalse(direct_parity(log.replace(key, "missing", 1)))

    def test_pack_replacement_blocks_switch(self):
        import qwen_h64_switch as switch
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pack = root/"model"
            pack.write_bytes(b"first")
            stat = pack.stat()
            identity = {"packs":{"h64":[stat.st_size, stat.st_mtime_ns]}}
            (root/"chunk-0000.json").write_text(json.dumps(dict(identity=identity)))
            with patch.object(switch, "PAIRS", root), patch.dict(switch.reader.MODELS, h64=pack):
                switch.verify_pack()
                pack.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    switch.verify_pack()
