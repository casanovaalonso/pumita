"""Tiny CPU controls for the fixed-route BF16/H64 comparison."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/trellis_hip"))
import qwen_bf16_expert_error as probe
sys.path.insert(0, str(ROOT / "tests/reference"))
from trellis import inverse, transform
sys.path.pop(0)


class ExpertErrorTests(unittest.TestCase):
    def test_inverse_against_cpu_oracle(self):
        for width in (512, 2048):
            x = np.random.default_rng(width).standard_normal((3, width), dtype="f")
            np.testing.assert_array_equal(probe.inverse(x), inverse(x))

    def test_inverse_and_wraparound(self):
        table = probe.load_levels()
        block = np.zeros((2, 18), "u1")
        block[:, 1] = 60  # scale 1
        block[0, -1] = 192  # symbol 63 = 3
        decoded = probe.decode(block, (1, 128), table)
        expected = np.full((2, 64), table[0])
        expected[0, -1] = table[3]
        for i in range(5):
            expected[0, i] = table[3 << (2*i+2)]
        np.testing.assert_allclose(transform(decoded), expected.reshape(1, 128), atol=1e-6)
        block[0, 1] = 0
        with self.assertRaises(ValueError):
            probe.decode(block, (1, 128), table)

    def test_projection_isolation_and_weighted_output(self):
        one = np.ones((1, 1), "f")
        ref = (one, one, one)
        pairs = [(ref, (one, one*2, one)), (ref, (one, one, one*3))]
        ids = np.array([[0, 1], [1, 0]])
        p = np.array([[.75, .25], [.25, .75]])
        totals = {}
        result = probe.measure(np.ones((2, 1), "f"), ids, p, pairs.__getitem__, totals)
        self.assertEqual(result["expert_rows"], {"0": 2, "1": 2})
        for key, expected in dict(gate=0, up=.5**.5, swiglu=.5**.5,
                                  down_isolated=2**.5, output=2.5**.5,
                                  weighted_output=1.25, weighted_restore_gate=1.25,
                                  weighted_restore_up=.5, weighted_restore_down=.75).items():
            self.assertAlmostEqual(result["metrics"][key]["relative_l2"], expected, places=6)
            self.assertEqual(totals[key].report(), result["metrics"][key])
        json.dumps(result, allow_nan=False)

    def test_restore_damaged_projection(self):
        x = np.ones((1, 1), "f")
        for i, damaged in enumerate(("gate", "up", "down")):
            candidate = [x, x, x]
            candidate[i] = x*2
            result = probe.measure(x, np.array([[0]]), None,
                                   lambda _: ([x]*3, candidate), {})
            scores = result["metrics"]
            self.assertNotIn("weighted_output", scores)
            self.assertGreater(scores["output"]["relative_l2"], 0)
            for name in ("gate", "up", "down"):
                expected = 0 if damaged == name else scores["output"]["relative_l2"]
                self.assertEqual(scores["restore_"+name]["relative_l2"], expected)

    def test_bf16_probe(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            inv = dict(revision="test", index_sha256="index")
            x = path / "layer-00.bf16"
            ids = path / "layer-00.ids"
            np.full((512, 2048), 0x3f80, "<u2").tofile(x)
            np.tile(np.arange(8, dtype="<u2"), (512, 1)).tofile(ids)
            meta = dict(**inv, layer=0, tokens=512, fit_sha256=probe.PROBE_FIT,
                        inputs_sha256=probe.digest(x), ids_sha256=probe.digest(ids),
                        counts=[512]*8 + [0]*248)
            (path / "layer-00.json").write_text(json.dumps(meta))
            inputs, hashes = probe.read_probe(path, 3, [0], inv)
            self.assertEqual(len(hashes), 3)
            np.testing.assert_array_equal(inputs[0][0], np.ones((3, 2048)))
            self.assertIsNone(inputs[0][2])
            with ids.open("r+b") as stream:
                stream.write(b"xx")
            with self.assertRaisesRegex(ValueError, "ids_sha256"):
                probe.read_probe(path, 3, [0], inv)

    def test_zero_and_nonfinite(self):
        a = np.zeros((1, 1))
        err = probe.Error()
        err.add(a, a)
        self.assertEqual(err.report()["relative_l2"], 0)
        err.add(a, a+1)
        self.assertIsNone(err.report()["relative_l2"])
        self.assertIsNone(err.report()["cosine"])
        with self.assertRaises(ValueError):
            err.add(a, a+np.nan)

    def test_decode_snapshot(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "dec-0127-01.bin"
            data = np.zeros((40, 6160), "<f4")
            data[1, 4096:6144] = 2.
            data[1, 6144:6152].view("<i4")[:] = np.arange(8)
            data[1, 6152:] = .125
            data.tofile(path)
            with self.assertRaisesRegex(ValueError, "Missing requested trace"):
                probe.read_trace(path.parent, 1, [1], first=126)
            inputs, hashes = probe.read_trace(path.parent, 1, [1], first=127)
            x, ids, p = inputs[1]
            np.testing.assert_array_equal(x, np.full((1, 2048), 2.))
            np.testing.assert_array_equal(ids, np.arange(8)[None, :])
            np.testing.assert_array_equal(p, np.full((1, 8), .125))
            self.assertEqual(hashes[path.name], probe.digest(path))
            for index, value in [(4096, np.nan), (6145, 0), (6152, .5), (6152, np.inf)]:
                bad = data.copy()
                bad[1, index] = value
                bad.tofile(path)
                with self.assertRaises(ValueError):
                    probe.read_trace(path.parent, 1, [1])
            path.write_bytes(b"short")
            with self.assertRaises(ValueError):
                probe.read_trace(path.parent, 1, [1])


if __name__ == "__main__":
    unittest.main()
