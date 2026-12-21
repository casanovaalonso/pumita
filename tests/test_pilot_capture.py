"""M05 synthetic capture, resumability and separation of the fit split."""
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from test_calibration_mask import Tiny
from quant_amd import pilot_capture as pilot, units
from quant_amd.device import DeviceReport
from quant_amd.sensitivity import Block, Unit
from evaluation.manifest import digest, file_digest, write_once

sys.path.insert(0, str(Path(__file__).resolve().parent / "reference"))
from trellis import transform
sys.path.pop(0)


def full_reference(model, token, label, mask):
    """Tiny is pointwise. Differentiate the five active layers in one graph."""
    x = model.inputs[token:token+1]
    weights, inputs = {}, {}
    for i in units.LAYERS:
        # Tiny shares the same numerical weights. Independent leaves give per-layer scores.
        gate, up, down = [model.matrices[p].clone().requires_grad_() for p in ("gate", "up", "down")]
        weights[i] = gate, up, down
        h = torch.nn.functional.silu(x @ gate.T) * (x @ up.T)
        inputs[i] = [transform(t.detach().numpy()).reshape(-1, 64) for t in (x, x, h)]
        x = x + h @ down.T
    logp = model.logits(x).log_softmax(-1)[0, label]
    logp.backward()
    grads = {i: [transform(w.grad.numpy()).reshape(128, 2, 64) for w in ws]
             for i, ws in weights.items()}
    for u in mask:
        blocks = (u.gate, u.up, u.down)
        g = np.concatenate([a[b.row, b.block] for a, b in zip(grads[u.layer], blocks)])
        z = np.concatenate([a[b.block] for a, b in zip(inputs[u.layer], blocks)])
        yield g, z


class PilotCaptureTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.mask = Path(folder.name)
        self.out = self.mask / "capture"
        self.enterContext(patch.object(units, "WIDTH", 128))
        self.enterContext(patch.object(units, "INTERMEDIATE", 128))
        rng = np.random.default_rng(42)
        self.fit = [dict(id=str(j), tokens=rng.integers(5, size=256).tolist()) for j in range(512)]
        self.units = tuple(Unit(layer, Block(i, 1), Block(i, 1), Block(i, i % 2))
                           for layer in units.LAYERS for i in range(32))
        self.mask_hash = units.freeze_units(self.mask/"units.json", self.units,
                                            fit_sha256=digest(self.fit), n=16, seed=11,
                                            traces_sha256="b"*64)
        self.view = dict(fit=self.fit, dev=["deliberately no windows"])
        self.report = dict(fit_sha256=digest(self.fit), n=16, seed=11, traces_sha256="b"*64,
                           view_sha256=digest(self.view), calibration_sha256=digest(self.fit[:16]),
                           protocol_sha256=file_digest(pilot.PROTOCOL), eligible_units_sha256=self.mask_hash,
                           gguf=pilot.TEACHER, draws_sha256="a"*64)
        write_once(self.mask/"run.json", self.report)

    def capture(self, model=None, seed=29):
        return pilot.capture(model, view=self.view, mask=self.mask, mask_sha256=self.mask_hash,
                             seed=seed, n=16, out=self.out)

    def test_cost_per_invocation(self):
        device = DeviceReport("uuid:synthetic", 0, "fake", {}, {}, {})
        model = Tiny()
        gguf = self.mask / "teacher"
        argv = ["pilot", "--gguf", str(gguf), "--mask", str(self.mask),
                "--mask-sha256", self.mask_hash, "--view", "unused", "--seed", "29",
                "--out", str(self.out)]
        with (patch.object(sys, "argv", argv),
              patch.object(pilot, "load_view", return_value=self.view),
              patch.object(pilot, "file_digest", lambda p: pilot.TEACHER if p == gguf else file_digest(p)),
              patch.object(pilot, "certify_device", return_value=device),
              patch.object(pilot, "Model", return_value=model),
              patch.object(torch.cuda, "synchronize") as sync,
              patch.object(torch.cuda, "reset_peak_memory_stats") as reset,
              patch.object(torch.cuda, "max_memory_reserved", return_value=32768),
              patch.object(torch.cuda, "max_memory_allocated", return_value=2048),
              patch.object(torch.cuda, "empty_cache")):
            pilot.main()
            pilot.main()
        self.assertEqual(len(model.calls), 2)
        costs = [json.loads(p.read_bytes()) for p in self.out.glob("cost-*.json")]
        self.assertEqual(len(costs), 2)
        self.assertEqual(reset.call_count, 2)
        self.assertEqual(sync.call_count, 4)
        self.assertEqual(sorted(c["cached_shards"] for c in costs), [0, 2])
        for cost in costs:
            self.assertEqual((cost["n"], cost["seed"]), (16, 29))
            self.assertIs(cost["resumed"], bool(cost["cached_shards"]))
            self.assertEqual(cost["index_sha256"], file_digest(self.out / "index-016.json"))
            self.assertEqual(cost["torch_max_memory_allocated_bytes"], 2048)
            self.assertEqual(cost["torch_max_memory_reserved_bytes"], 32768)
            self.assertGreater(cost["peak_working_set_bytes"], 0)
            self.assertGreater(cost["device_seconds"], 0)
            self.assertGreaterEqual(cost["wall_seconds"], cost["device_seconds"])

    def test_paired_activations_and_gradients(self):
        model = Tiny()
        result = self.capture(model)
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(result.units, self.units)
        self.assertEqual(result.eligible_units_sha256, self.mask_hash)
        self.assertEqual(result.fit_hash(16), digest(self.fit[:16]))
        self.assertEqual(result.seed, 29)
        self.assertEqual(result.prefix_hash(16), digest(dict(seed=29, draws=[
            asdict(d) for d in result.sample_ids])))
        for d in result.sample_ids:
            self.assertEqual(d.weight, 1/16)
        u = self.units[1]
        actual_g = np.stack([result.matrix(unit, 16) for unit in self.units])
        actual_x = np.stack([result.activations(unit, 16) for unit in self.units])
        for j, draw in enumerate(result.sample_ids):
            token = self.fit[j]["tokens"][draw.position]
            g, x = zip(*full_reference(model, token, draw.label, self.units))
            np.testing.assert_allclose(actual_g[:, j], np.array(g) / 4, rtol=0, atol=1e-14)
            np.testing.assert_allclose(actual_x[:, j], x, rtol=0, atol=1e-14)
        reread = self.capture()
        np.testing.assert_array_equal(result.matrix(u, 16), reread.matrix(u, 16))
        def read(index_sha256):
            return pilot.load_capture(view=self.view, mask=self.mask, mask_sha256=self.mask_hash,
                                      n=16, seed=29, out=self.out, index_sha256=index_sha256)
        with self.assertRaises(ValueError):
            read("f"*64)
        index_sha256 = file_digest(self.out / "index-016.json")
        self.assertEqual(read(index_sha256).prefix_hash(16), result.prefix_hash(16))
        (self.out / "index-016.json").unlink()
        with self.assertRaises(FileNotFoundError):
            read(index_sha256)
        with self.assertRaises(ValueError):
            result.matrix(u, 64)
        with self.assertRaises(ValueError):
            self.capture(seed=47)
        path = self.out / "fit-001.npz"
        with np.load(path) as data:
            arrays = dict(data)
        arrays["activations"][0] *= -1
        np.savez(path, **arrays)
        with self.assertRaises(ValueError):
            self.capture()

    def test_mask_and_split(self):
        with self.assertRaises(ValueError):
            self.capture(seed=13)
        original = self.mask_hash
        self.mask_hash = "0"*64
        with self.assertRaises(ValueError):
            self.capture()
        self.mask_hash = original
        self.fit.reverse()
        with self.assertRaises(ValueError):
            self.capture()
        self.assertFalse(self.out.exists())

    def test_draw_match_with_frozen_mask(self):
        with self.assertRaisesRegex(ValueError, "M04 draws"):
            self.capture(Tiny(), seed=11)
        self.assertFalse((self.out/"index-016.json").exists())
