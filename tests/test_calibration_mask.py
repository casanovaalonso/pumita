"""M04 runner contract. Synthetic linear layers and generated contexts on CPU."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from test_sensitivity import Teacher, UNIT
import qwen3_calibration_mask as runner
import qwen3_transfer as m03
from evaluation.data import DOMAINS
from evaluation.manifest import digest, file_digest, write_once
from quant_amd import units
from quant_amd.device import DeviceReport
from quant_amd.model import TYPE, PROJS, mlp


class Tiny(Teacher):
    depth = 34

    def __init__(self):
        super().__init__()
        self.calls = []

    def embedding(self, ids):
        self.calls.append(ids.copy())
        return super().embedding(ids)

    def layer(self, x, i, gains=None, observe=None):
        if i not in units.LAYERS:
            # CPU .cpu() does not copy. Each saved layer needs its own leaf for .grad.
            return x.clone()
        return x + mlp(x, self.matrices, dict.fromkeys(PROJS, TYPE.F32), gains, observe)


class CalibrationMask(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name)
        self.out = self.base / "out"
        self.ref = self.base / "ref"
        self.ref.mkdir()
        rng = np.random.default_rng(42)
        fit = [dict(id=str(j), domain=DOMAINS[j % 4], tokens=rng.integers(5, size=256).tolist())
               for j in range(512)]
        self.view = dict(fit=fit, dev=[dict(id=f"dev-{j}") for j in range(256)])
        self.gpu = DeviceReport("uuid:synthetic", 0, "fake", {}, {}, {})
        self.model = Tiny()
        probes = tuple(replace(UNIT, layer=i) for i in units.LAYERS)
        gguf = self.base / "teacher"
        gguf.write_bytes(b"synthetic")
        protocol = json.loads(runner.PROTOCOL.read_bytes())
        teacher = protocol["local_reference"]["bf16_sha256"]
        self.enterContext(patch.object(units, "WIDTH", 128))
        self.enterContext(patch.object(units, "INTERMEDIATE", 128))
        self.enterContext(patch.object(m03, "UNITS", probes))
        self.enterContext(patch.object(runner, "load_view", return_value=self.view))
        self.enterContext(patch.object(runner, "certify_device", return_value=self.gpu))
        self.enterContext(patch.object(runner, "file_digest",
                                       lambda p: teacher if p == gguf else file_digest(p)))
        self.enterContext(patch.object(runner, "Model", return_value=self.model))
        self.sync = self.enterContext(patch.object(torch.cuda, "synchronize"))
        self.clear = self.enterContext(patch.object(torch.cuda, "empty_cache"))
        self.enterContext(patch.object(sys, "argv", ["mask", "--gguf", str(gguf), "--view", "fake",
                                                     "--reference", str(self.ref), "--out", str(self.out)]))
        seeds = {s: [m03.shard_seed(11, s, j) for j in range(len(rows)//8)]
                 for s, rows in self.view.items()}
        context = dict(gguf=teacher, seed=11, shard_seeds=seeds, units=[asdict(u) for u in probes],
                       view_sha256=digest(self.view), fit_sha256=digest(fit),
                       dev_sha256=digest(self.view["dev"]), device=asdict(self.gpu),
                       torch=torch.__version__, numpy=np.__version__, sources=runner.reference_sources())
        run = write_once(self.ref/"run.json", context)
        m03.capture(Tiny(), [m03.Prefix(r["id"], r["tokens"]) for r in fit[:16]], probes, 11, "fit", self.ref, run)

    def test_mask_and_budget(self):
        runner.main()
        report = json.loads((self.out/"run.json").read_bytes())
        mask = self.out/"units.json"
        frozen = units.load_units(mask, report["eligible_units_sha256"])
        self.assertEqual(len(frozen), 160)
        self.assertEqual(json.loads(mask.read_bytes())["calibration"]["n"], 16)
        self.assertEqual(report["calibration_sha256"], digest(self.view["fit"][:16]))
        self.assertEqual(len(self.model.calls), 2)
        for index, ids in enumerate(self.model.calls):
            expected = [r["tokens"][:ids.shape[1]] for r in self.view["fit"][index*8:index*8+8]]
            np.testing.assert_array_equal(ids, expected)
        self.sync.assert_called_once()
        self.clear.assert_called_once()
        with self.assertRaises(FileExistsError):
            runner.main()
        self.assertEqual(len(self.model.calls), 2)

    def test_preflight(self):
        missing = self.ref/"fit-001.npz"
        missing.unlink()
        with self.assertRaises(FileNotFoundError):
            runner.main()
        self.assertFalse(missing.exists())
        self.view["fit"].reverse()
        with self.assertRaises(ValueError):
            runner.main()
        self.assertFalse(self.model.calls)

    def mutate_draw(self, key, value):
        path = self.ref/"fit-000.npz"
        with np.load(path) as a:
            meta = json.loads(a["metadata"].item())
            values = a["values"]
        meta["draws"][0][key] = value
        np.savez(path, values=values, metadata=json.dumps(meta), checksum=digest(meta))

    def test_wrong_local_weight(self):
        self.mutate_draw("weight", 1/512)
        with self.assertRaises(ValueError):
            runner.main()
        self.assertFalse(self.model.calls)

    def test_wrong_label_rejected_and_released(self):
        self.mutate_draw("label", 51)
        with self.assertRaisesRegex(ValueError, "draws differ"):
            runner.main()
        self.assertEqual(len(self.model.calls), 1)
        self.clear.assert_called_once()
        self.assertFalse((self.out/"units.json").exists())
