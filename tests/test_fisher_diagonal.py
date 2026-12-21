"""Synthetic CPU controls for the calibration-only H64 sensitivities."""
from dataclasses import replace
from unittest import TestCase

import numpy as np
import torch

from test_sensitivity import Teacher, PREFIXES, UNIT
from amd_q2 import rotate
from quant_amd.model import PROJS
from quant_amd.sensitivity import collect
from quant_amd.diagonal import collect_diagonal, block_traces, accumulate_diagonal


class FisherDiagonal(TestCase):
    def test_draw_integrity(self):
        traces, draws = collect_diagonal(Teacher(), PREFIXES[:2], [0], 11)
        first, second = draws
        for fields in (dict(document_id=" "), dict(position=128.5), dict(label=1.2),
                       dict(prefix_sha256="bad"), dict(prefix_sha256=first.prefix_sha256)):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                accumulate_diagonal([(traces, (first, replace(second, **fields)))], expected_count=2)
        duplicate = replace(first, document_id="other", weight=1.)
        with self.assertRaises(ValueError):
            accumulate_diagonal([(traces, draws), (traces, (duplicate,))], expected_count=3)

    def test_square_in_fp64(self):
        x = torch.zeros(1, 1, 64, dtype=torch.float32)
        dy = torch.ones(1, 1, 1, dtype=torch.float32)
        for value in (1e-22, 1e22):
            with self.subTest(value=value):
                x[0, 0, 1] = value
                expected = float(x[0, 0, 1])**2
                np.testing.assert_allclose(block_traces(x, dy)[0, 0], expected, atol=0, rtol=1e-14)

    def test_accumulate_disjoint_shards(self):
        first = collect_diagonal(Teacher(), PREFIXES[:3], [0], 11)
        last = collect_diagonal(Teacher(), PREFIXES[3:], [0], 23)
        total = accumulate_diagonal(iter([first, last]), expected_count=4)
        for p in PROJS:
            np.testing.assert_array_equal(total[0][p], first[0][0][p]+last[0][0][p])
        traces, draws = last
        bad = {0: dict(traces[0], down=traces[0]["down"][:1])}
        negative = {0: dict(traces[0], up=-traces[0]["up"])}
        wrong_weight = (replace(draws[0], weight=.5),)
        for shards, count in (([first, first], 6), ([first], 4), ([first, last], 3),
                              ([first, (bad, draws)], 4), ([(negative, draws)], 1),
                              ([(traces, wrong_weight)], 1), ([], 0)):
            with self.assertRaises(ValueError):
                accumulate_diagonal(shards, expected_count=count)

    def test_autograd_and_draws(self):
        ref = collect(Teacher(), PREFIXES, [UNIT], 29)
        traces, draws = collect_diagonal(Teacher(), PREFIXES, [0], 29,
                                        tile_rows=37, expected_draws=ref.sample_ids)
        self.assertEqual(draws, ref.sample_ids)
        teacher = Teacher()
        for w in teacher.matrices.values():
            w.requires_grad_()
        expected = {p: np.zeros((128, 2)) for p in PROJS}
        for prefix, draw in zip(PREFIXES, draws, strict=True):
            x = teacher.embedding(prefix.tokens[None, :draw.position+1])
            y = teacher.logits(teacher.layer(x, 0)[:, -1])
            score = y.log_softmax(-1)[0, draw.label]
            gradients = torch.autograd.grad(score, tuple(teacher.matrices.values()))
            for p, grad in zip(PROJS, gradients, strict=True):
                expected[p] += rotate(grad).view(128, 2, 64).square().sum(-1).numpy()
        for p in PROJS:
            self.assertEqual(traces[0][p].dtype, np.dtype("<f8"))
            np.testing.assert_allclose(traces[0][p], expected[p], rtol=1e-11, atol=1e-14)
            b = getattr(UNIT, p)
            raw = ref.fragment(UNIT, p).values
            self.assertAlmostEqual(traces[0][p][b.row, b.block], np.sum(raw**2), places=13)

    def test_reduce_time_not_documents(self):
        # Opposite documents cancel if mixed. The second row instead cancels
        # across positions, so squaring per token would give spurious mass.
        x = torch.zeros(2, 2, 128)
        x[:, :, 1] = 1.
        dy = torch.tensor([[[1., 1.], [1., -1.]], [[-1., 1.], [-1., -1.]]])
        for rows in (1, 2, 128):
            traces = block_traces(x, dy, tile_rows=rows)
            np.testing.assert_array_equal(traces, [[0., 8.], [0., 0.]])

    def test_alignment(self):
        draws = collect(Teacher(), PREFIXES, [UNIT], 11).sample_ids
        for bad in (draws[::-1], draws[:-1], (replace(draws[0], label=99), *draws[1:])):
            with self.assertRaises(ValueError):
                collect_diagonal(Teacher(), PREFIXES, [0], 11, expected_draws=bad)
        for layers in ([], [0, 0], [1]):
            with self.assertRaises(ValueError):
                collect_diagonal(Teacher(), PREFIXES, layers, 11)
        with self.assertRaises(ValueError):
            collect_diagonal(Teacher(), PREFIXES*2, [0], 11)
        x = torch.ones(3, 5, 64)
        for bad in (x[:2], x[:, :-1], x.double()):
            with self.assertRaises(ValueError):
                block_traces(x, bad)
        with self.assertRaises(ValueError):
            block_traces(x, x, tile_rows=0)
