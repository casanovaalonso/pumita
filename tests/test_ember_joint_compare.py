import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import save_file
import importlib.util

spec = importlib.util.spec_from_file_location("ember_joint_compare",
                                             Path(__file__).parent/"reference/ember_joint_compare.py")
compare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(compare)
check_pair, summarize = compare.check_pair, compare.summarize


class JointComparisonTests(unittest.TestCase):
    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.base = Path(cache.name) / "base.safetensors"
        self.trial = Path(cache.name) / "trial.safetensors"
        blocks = {}
        for expert, value in [(0, 1.), (1, -2.), (2, 0.)]:
            data = np.zeros((2,18), dtype="u1")
            data[:, :2] = np.full((2,1), value, "<f2").view("u1")
            blocks[f"blocks.1.ffn.w_gate.{expert}"] = data
        blocks["other"] = np.ones(3, dtype="u1")
        save_file(blocks, self.base, metadata={"promoted": "[1,2]"})
        self.original = self.base.read_bytes()
        self.start = 8 + int.from_bytes(self.original[:8], "little")
        self.header = json.loads(self.original[8:self.start])

    def patch(self, key, payload, offset=0):
        pos = self.start + self.header[key]["data_offsets"][0] + offset
        self.trial.write_bytes(self.original[:pos] + payload + self.original[pos+len(payload):])

    def test_allowed_scale_changes(self):
        for e, value in ((0,1.2),(1,-1.6)):
            self.patch(f"blocks.1.ffn.w_gate.{e}", np.float16(value).tobytes())
            self.assertEqual(check_pair(self.base,self.trial)["w_gate"],1)

    def test_reject_invalid_scales(self):
        for e, val in ((0,0.), (0,1.21), (0,-1.), (1,2.), (1,-1.59),
                       (1,float("inf")), (0,float("nan")), (2,0.1), (2,-0.)):
            self.patch(f"blocks.1.ffn.w_gate.{e}", np.float16(val).tobytes())
            with self.assertRaises(ValueError):
                check_pair(self.base,self.trial)

    def test_reject_changed_bytes(self):
        for key, offset in [("other",0),("blocks.1.ffn.w_gate.1",2)]:
            self.patch(key,b"\x05",offset)
            with self.assertRaises(ValueError):
                check_pair(self.base,self.trial)
        for altered in [self.original[:-1], self.original.replace(b"[1,2]",b"[1,0]")]:
            self.trial.write_bytes(altered)
            with self.assertRaises(ValueError):
                check_pair(self.base,self.trial)

    def test_aggregate(self):
        result = summarize(np.array([[np.log(2.),.25],[np.log(8.),.75]]))
        self.assertAlmostEqual(result["ppl"],4.)
        self.assertAlmostEqual(result["kl"],.5)

    def test_exact_fold(self):
        scales = np.array([[1.,2.],[-1.,0.]],"<f2")
        gains = np.array([1.125,.875],"f")
        folded = (scales*gains[:,None]).astype("<f2")
        compare.verify_fold(scales,folded,gains)
        folded[0,1] = 2.
        with self.assertRaises(ValueError):
            compare.verify_fold(scales,folded,gains)
