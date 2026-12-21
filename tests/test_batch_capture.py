"""M03 batch equivalence on a causal CPU teacher with synthetic windows."""
from dataclasses import replace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from test_sensitivity import Teacher, UNIT
from quant_amd.model import Model, PROJS, TYPE
from quant_amd.sensitivity import Block, Prefix, collect
from quant_amd.batch_capture import collect_batch


UNITS = (UNIT, replace(UNIT, up=Block(9, 1)))
DOCS = tuple(Prefix(str(i), row) for i, row in enumerate(
    np.random.default_rng(16).integers(0, 5, size=(8, 256))))


class AttentionTeacher(Teacher):
    """Exercise Model's actual causal attention, including q.split(4)."""
    layer = Model.layer
    depth = 2

    def __init__(self):
        super().__init__()
        rng = torch.Generator().manual_seed(23)
        self.inputs = torch.randn(5, 512, generator=rng)/16
        self.scale = torch.ones(512)
        self.head = torch.randn(5, 512, generator=rng)/32
        self.matrices = {p: torch.randn(128, 512, generator=rng)/32 for p in PROJS}
        self.matrices["down"] = self.matrices["down"].T.contiguous()
        self.params = {}
        for i in range(self.depth):
            for name, width in (("q", 512), ("k", 128), ("v", 128), ("output", 512)):
                self.params[f"blk.{i}.attn_{name}.weight"] = torch.randn(width, 512, generator=rng)/32
            for name in ("q_norm", "k_norm"):
                self.params[f"blk.{i}.attn_{name}.weight"] = torch.ones(128)

    def weight(self, key, rows=slice(None)):
        if key in self.params:
            return self.params[key][rows]
        return super().weight(key, rows)

    def ffn(self, i):
        return self.matrices, dict.fromkeys(PROJS, TYPE.F32)


class BatchCapture(TestCase):
    def test_attention_fp32(self):
        model = AttentionTeacher()
        units = (UNIT, replace(UNIT, layer=1))
        sequential = collect(model, DOCS, units, 11)
        batch = collect_batch(model, DOCS, units, 11)
        self.assertEqual(batch.sample_ids, sequential.sample_ids)
        for unit in units:
            reference = sequential.matrix(unit)
            self.assertGreater(np.linalg.norm(reference), 1e-6)
            relative = np.linalg.norm(batch.matrix(unit)-reference)/np.linalg.norm(reference)
            self.assertLess(relative, 1e-5)

    def test_same_draws_and_individual_scores(self):
        for seed in (11, 29 + (3 << 32), 47):
            teacher = Teacher()
            ref = collect(teacher, DOCS, UNITS, seed)
            with patch.object(teacher, "forward", wraps=teacher.forward) as forward, \
                    patch.object(teacher, "layer", wraps=teacher.layer) as layer:
                bank = collect_batch(teacher, DOCS, UNITS, seed)
            forward.assert_called_once()
            self.assertEqual(layer.call_count, 2)  # forward plus one VJP recomputation
            self.assertEqual(bank.sample_ids, ref.sample_ids)
            self.assertGreater(len({d.position for d in bank.sample_ids}), 1)
            self.assertGreater(len({d.label for d in bank.sample_ids}), 1)
            self.assertEqual([d.weight for d in bank.sample_ids], [1/8]*8)
            for actual, expected in zip(bank.fragments, ref.fragments, strict=True):
                np.testing.assert_allclose(actual.values, expected.values, atol=1e-13, rtol=1e-11)
                self.assertFalse(actual.values.flags.writeable)
            for unit in UNITS:
                raw = np.concatenate([f.values for f in ref.fragments if f.unit == unit], axis=1)
                np.testing.assert_allclose(bank.matrix(unit), raw/np.sqrt(8), atol=1e-13, rtol=1e-11)

    def test_causality_and_isolation(self):
        teacher = Teacher()
        bank = collect_batch(teacher, DOCS, UNITS, 11)
        changed = []
        for doc, draw in zip(DOCS, bank.sample_ids, strict=True):
            ids = doc.tokens.copy()
            ids[draw.position+1:] = (ids[draw.position+1:]+1)%5
            changed.append(replace(doc, tokens=ids))
        causal = collect_batch(teacher, changed, UNITS, 11)
        self.assertEqual(bank.sample_ids, causal.sample_ids)
        np.testing.assert_array_equal(bank.matrix(UNIT), causal.matrix(UNIT))
        changed[2] = replace(DOCS[2], tokens=np.zeros(256, dtype=int))
        other = collect_batch(teacher, changed, UNITS, 11)
        for i in range(8):
            if i == 2:
                self.assertFalse(np.array_equal(bank.matrix(UNIT)[i], other.matrix(UNIT)[i]))
            else:
                self.assertEqual(bank.sample_ids[i], other.sample_ids[i])
                np.testing.assert_array_equal(bank.matrix(UNIT)[i], other.matrix(UNIT)[i])

    def test_mixed_rows_and_bad_windows(self):
        teacher = Teacher()
        bank = collect_batch(teacher, DOCS, UNITS, 11)
        gate, *rest = bank.fragments
        mixed = replace(gate, values=np.roll(gate.values, 1, axis=0))
        with self.assertRaises(ValueError):
            replace(bank, fragments=(mixed, *rest)).matrix(UNIT)
        single = collect_batch(teacher, DOCS[:1]*8, UNITS, 11)
        self.assertEqual(len(single.sample_ids), 1)
        self.assertEqual(single.sample_ids[0].weight, 1.)
        np.testing.assert_allclose(single.matrix(UNIT), bank.matrix(UNIT)[:1]*np.sqrt(8), atol=1e-13)
        for docs in ([], [Prefix("x", [0]*255)], [Prefix("y", [-1]*256)],
                     DOCS + (Prefix("extra", [0]*256),)):
            with self.assertRaises(ValueError):
                collect_batch(teacher, docs, UNITS, 11)
