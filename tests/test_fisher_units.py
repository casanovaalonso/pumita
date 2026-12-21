"""Synthetic selection against an exhaustive oracle, including FP64 ties."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd.units import freeze_units, load_units, select_layer, select_units, traces_sha256
from quant_amd.recipe import development_recipe


def traces(width=64, intermediate=128):
    return dict(gate=np.zeros((intermediate, width // 64)),
                up=np.zeros((intermediate, width // 64)),
                down=np.zeros((width, intermediate // 64)))


def exhaustive(t, count):
    a = t["gate"] + t["up"]
    b = t["down"]
    order = sorted((-(a[i, j] + b[o, i % b.shape[1]]), i, j, o)
                   for i, j in np.ndindex(a.shape) for o in range(len(b)))
    left, right, chosen = set(), set(), []
    for _, i, j, o in order:
        r = i % b.shape[1]
        if (i, j) in left or (o, r) in right:
            continue
        left.add((i, j))
        right.add((o, r))
        chosen.append((i, j, o))
        if len(chosen) == count:
            break
    return chosen


class UnitTests(unittest.TestCase):
    def test_exhaustive(self):
        rng = np.random.default_rng(42)
        for width, intermediate in ((64, 64), (128, 192), (192, 128)):
            t = traces(width, intermediate)
            for x in t.values():
                x[:] = rng.integers(0, 5, size=x.shape)
            expected = exhaustive(t, 32)
            units = select_layer(0, t)
            self.assertEqual([(u.gate.row, u.gate.block, u.down.row) for u in units], expected)
            self.assertTrue(all(u.gate == u.up and u.down.block == u.gate.row % (intermediate // 64)
                                for u in units))

    def test_zero_signal_and_rounding_ties(self):
        t = traces()
        for case in range(3):
            if case == 1:
                t["gate"][2] = 1.
                t["down"][0, 0] = 1e20
            if case == 2:
                t["gate"][1] = 1e25
                t["down"][1, 1] = 1.
            units = select_layer(1, t)
            self.assertEqual([(u.gate.row, u.gate.block, u.down.row) for u in units], exhaustive(t, 32))

    def test_reject_invalid(self):
        for value in (np.nan, np.inf, -1.):
            t = traces()
            t["up"][-1, -1] = value
            with self.assertRaises(ValueError):
                select_layer(0, t)
        for t in (dict(traces(), down=np.zeros((64, 1))), dict(traces(), gate=np.zeros((64, 1))),
                  traces(64, 65), traces(0, 64), {}):
            with self.assertRaises(ValueError):
                select_layer(0, t)
        for count in (False, 0, 65, 1.5):
            with self.assertRaises(ValueError):
                select_layer(0, traces(64, 64), count=count)
        with self.assertRaises(ValueError):
            select_layer(2, traces())
        with self.assertRaises(ValueError):
            select_units({}, ["not_a_projection"])
        with self.assertRaises(ValueError):
            select_units({0: traces()}, [])
        with self.assertRaises(ValueError):
            select_layer(0, dict(traces(), gate=np.ones((128, 1), dtype=complex)))

    def test_exhausted_group_and_down_overlap(self):
        t = traces()
        t["gate"][::2] = 8.
        units = select_layer(18, t, count=128)
        self.assertEqual(len({u.down for u in units}), 128)
        self.assertEqual(len({u.gate for u in units}), 128)
        self.assertEqual([u.down.block for u in units], [0]*64 + [1]*64)

    def test_protocol_and_freeze(self):
        method = development_recipe()["method"]
        layers = method["pilot_layers"]
        t = traces(4096, 12288)
        t["up"][-1, -1] = 5.
        t["down"][-1, -1] = 9.
        by_layer = dict.fromkeys(reversed(layers), t)
        units = select_units(by_layer, ["blk.2.ffn_up.weight"])
        self.assertEqual([u.layer for u in units], [i for i in layers for _ in range(method["pilot_units_per_layer"])])
        self.assertEqual((units[0].gate.row, units[0].gate.block, units[0].down.row, units[0].down.block),
                         (12287, 63, 4095, 191))
        blocks = {(u.layer, p, getattr(u, p)) for u in units for p in ("gate", "up", "down")}
        self.assertEqual(len(blocks) * 64, 30720)
        partial = select_units(by_layer, ["blk.1.ffn_gate.weight"])
        self.assertFalse(any(u.layer == 1 for u in partial))
        meta = dict(fit_sha256="a"*64, n=512, seed=11, traces_sha256=traces_sha256(by_layer))
        self.assertEqual(meta["traces_sha256"], traces_sha256(dict.fromkeys(layers, t)))
        t["gate"][0, 0] = 1.
        self.assertNotEqual(meta["traces_sha256"], traces_sha256(by_layer))
        t["gate"][0, 0] = 0.
        bad_layers = by_layer.copy()
        bad_layers[False] = bad_layers.pop(0)
        with self.assertRaises(ValueError):
            traces_sha256(bad_layers)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.json"
            overlap = replace(units[2], gate=units[1].gate, up=units[1].up)
            self.assertEqual(units[1].down.block, units[2].down.block)
            repeated_down = replace(units[2], down=units[1].down)
            for invalid in (partial, units[:-1], (*units[:2], overlap, *units[3:]),
                            (*units[:2], repeated_down, *units[3:]),
                            (replace(units[0], down=units[1].down), *units[1:])):
                with self.assertRaises(ValueError):
                    freeze_units(path, invalid, **meta)
                self.assertFalse(path.exists())
            with self.assertRaises(ValueError):
                freeze_units(path, units, **dict(meta, fit_sha256="bad"))
            digest = freeze_units(path, units, **meta)
            self.assertEqual(json.loads(path.read_bytes())["calibration"], meta)
            self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
            self.assertEqual(load_units(path, digest), units)
            with self.assertRaises(FileExistsError):
                freeze_units(path, units, **meta)
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaises(ValueError):
                load_units(path, digest)
