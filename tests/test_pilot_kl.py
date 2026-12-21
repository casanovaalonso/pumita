"""M05 local KL with synthetic CPU-only legal Trellis2 rows."""

from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from quant_amd import local_kl as kl
from quant_amd.model import Model, PROJS, TYPE, ffn_key, mlp, reverse_pairs
from quant_amd.sensitivity import Block, Unit
from evaluation.manifest import digest, write_once
from quant_amd.units import freeze_units
from quant_amd.recipe import development_recipe
from qwen3_trellis import levels


class Tiny(Model):
    depth = 3

    def __init__(self, source):
        self.device = "cpu"
        self.tensors = {}
        self.table = torch.from_numpy(levels())
        self.reverse = reverse_pairs("cpu")
        rng = np.random.default_rng(42)
        self.emb = torch.tensor(rng.normal(size=(11, 64)), dtype=torch.float32)
        self.head = torch.tensor(rng.normal(size=(64, 5))/8, dtype=torch.float32)
        for p in PROJS:
            if source:
                w = torch.tensor(rng.normal(size=(64, 64))/16, dtype=torch.bfloat16)
                raw, kind = w.view(torch.uint8).numpy(), TYPE.BF16
            else:
                raw = rng.integers(0, 256, (64, 18), dtype="u1")
                raw[:, :2] = np.array([.0625], dtype="<f2").view("u1")
                kind = TYPE.TRELLIS2
            self.tensors[ffn_key(1, p)] = SimpleNamespace(data=raw, tensor_type=kind)

    def embedding(self, ids):
        return self.emb[ids]

    def layer(self, x, i, gains=None, observe=None):
        if i == 1:
            return x + mlp(x, *self.ffn(i))
        return x + .01 * x.cumsum(dim=1) / 256

    def logits(self, x):
        return x @ self.head


class PilotKLTests(unittest.TestCase):
    def setUp(self):
        self.teacher = Tiny(True)
        self.parent = Tiny(False)
        self.unit = Unit(1, Block(7, 0), Block(7, 0), Block(3, 0))
        self.ids = torch.arange(4*256).reshape(4, 256) % 11
        self.codes = np.random.default_rng(24).integers(0, 256, (3, 4, 18), dtype="u1")
        for i, p in enumerate(PROJS):
            row = self.parent.tensors[ffn_key(1, p)].data[getattr(self.unit, p).row]
            self.codes[i, 0] = row
            self.codes[i, :, :2] = row[:2]

    def test_exact_against_full_forward(self):
        before = {k: t.data.copy() for k, t in self.parent.tensors.items()}
        observed = kl.measure(self.teacher, self.parent, self.ids, self.unit, self.codes)
        self.assertEqual(observed["max_original_logit_difference"], 0.)
        self.assertEqual(np.shape(observed["document_kl"]), (64, 4))
        self.assertEqual(len(observed["norms"]), 64)
        self.assertEqual(observed["targets"], 508)
        for k, t in self.parent.tensors.items():
            np.testing.assert_array_equal(t.data, before[k])
        z = self.teacher.logits(self.teacher.forward(self.ids)[:, 128:255]).double()
        for index, triple in enumerate(product(range(4), repeat=3)):
            candidate = Tiny(False)
            for i, p in enumerate(PROJS):
                row = getattr(self.unit, p).row
                candidate.tensors[ffn_key(1, p)].data[row] = self.codes[i, triple[i]]
            y = candidate.logits(candidate.forward(self.ids)[:, 128:255]).double()
            p, q = z.softmax(-1), y.softmax(-1)
            exact = (p * (p/q).log()).sum(-1).mean(-1)
            np.testing.assert_allclose(observed["document_kl"][index], exact.numpy(), atol=1e-12, rtol=0)
        self.assertGreater(np.ptp(observed["kl"]), 1e-7)
        streamed = kl.measure(self.teacher, self.parent, self.ids, self.unit, self.codes,
                              cache=False, expected_bank=observed["bank_hash"])
        self.assertEqual(observed, streamed)

    def test_bad_bank_rejected_before_forward(self):
        def unexpected(*args):
            self.fail("forward called on invalid bank")
        self.teacher.forward = unexpected
        with self.assertRaises(ValueError):
            kl.measure(self.teacher, self.parent, self.ids, self.unit, self.codes, expected_bank="0"*64)

    def test_reject_original_scale_and_shape(self):
        for slot, col in ((0, 4), (2, 0)):
            bad = self.codes.copy()
            bad[0, slot, col] ^= 1
            with self.assertRaises(ValueError):
                kl.measure(self.teacher, self.parent, self.ids, self.unit, bad)
        with self.assertRaises(ValueError):
            kl.measure(self.teacher, self.parent, self.ids[:, :-1], self.unit, self.codes)

    def test_rank_and_regret(self):
        costs = [1., 0., 0., 2.]
        result = kl.compare(costs, [2., 4., 4., 1.])
        self.assertAlmostEqual(result["spearman"], -1.)
        self.assertEqual(result["sign_matches"], 0)
        self.assertEqual(result["regret"], 3.)
        self.assertEqual(result["delta_kl"], [0., 2., 2., -1.])
        self.assertEqual(result["sign_kl"], [0, 1, 1, -1])
        self.assertEqual(result["sign_s"], [0, -1, -1, 1])
        self.assertIsNone(kl.compare(costs, [2.]*4)["spearman"])

    def test_external_pins(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"summary.json"
            digest = write_once(path, {"note": "synthetic"})
            with self.assertRaises(ValueError):
                kl.pinned(path, "0"*64)
            self.assertEqual(kl.pinned(path, digest), {"note": "synthetic"})
            path.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                kl.pinned(path, digest)

    def test_pinned_case_and_costs(self):
        view = dict(fit=list(range(512)), dev=list(range(256)))
        units = tuple(Unit(layer, Block(i, 0), Block(i, 0), Block(i, i))
                      for layer in (0, 1, 3, 18, 33) for i in range(32))
        recipe = development_recipe()
        refs = recipe["local_reference"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask = root/"units.json"
            mask_hash = freeze_units(mask, units, fit_sha256=digest(view["fit"]), n=16, seed=11,
                                     traces_sha256=digest("traces"))
            pins = dict(seed=11, n=16, rank=8, eligible_units_sha256=mask_hash,
                        calibration_fit_sha256=digest(view["fit"]), fit_sha256=digest(view["fit"][:16]),
                        dev_sha256=digest(view["dev"]), parent_sha256=refs["control_sha256"],
                        bf16_sha256=refs["bf16_sha256"], draws_sha256=digest("draws"))
            arm = dict(costs=list(range(64)), indices=[0, 0, 0], family="predictive",
                       bank_hash=digest("test bank"), mask_hash=mask_hash, prefix_hash=pins["draws_sha256"])
            record = dict(unit=asdict(units[128]), status="scored", pins=pins, table_sha256=kl.TABLE,
                          arms={"D": arm, "E": arm},
                          families={"predictive": dict(codes_hex=self.codes.tobytes().hex())})
            lines = [b"{}"] * 160
            lines[128] = json.dumps(record).encode()
            raw = b"\n".join(lines)
            (root/"records.jsonl").write_bytes(raw)
            costs = sha256(raw).hexdigest()
            summary = root/"summary.json"
            summary_hash = write_once(summary, dict(status="fit_only", materializable=True, pins=pins,
                                      plan_sha256=kl.PLAN, records_sha256=costs, view_sha256=digest(view)))
            args = dict(summary=summary, summary_sha256=summary_hash, cost_sha256=costs,
                        mask=mask, mask_sha256=mask_hash, view=view)
            unit, codes, _ = kl.load_case(**args)
            self.assertEqual(unit, units[128])
            np.testing.assert_array_equal(codes, self.codes)
            for key in ("summary_sha256", "mask_sha256", "cost_sha256"):
                with self.assertRaises(ValueError):
                    kl.load_case(**dict(args, **{key: digest("bad")}))
            (root/"records.jsonl").write_bytes(raw + b" ")
            with self.assertRaises(ValueError):
                kl.load_case(**args)
