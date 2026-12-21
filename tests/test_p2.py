import itertools
import struct
import unittest
from unittest.mock import patch

import torch

from tools import p2
from tools.p2 import _paths, decode, encode, fit_table, rerank, table


def _reference_paths(weights, diagonal, scales, t, beam=0):
    """Choose one path per group for fixed scales and additive costs."""
    batch, length = weights.shape
    states = torch.arange(t.numel(), device=t.device)
    # Each destination has four possible predecessors, in increasing order.
    predecessors = (states[:, None] >> 2) + (t.numel() // 4) * torch.arange(4, device=t.device)
    costs = weights.new_full((batch, t.numel()), torch.inf)
    costs[:, 0] = 0
    history = torch.empty((length, batch, t.numel()), dtype=torch.int16, device=t.device)
    values = scales[:, None] * t
    for pos in range(length):
        best, choice = costs[:, predecessors].min(dim=-1)
        costs = best + diagonal[:, pos, None] * (weights[:, pos, None] - values).square()
        history[pos] = predecessors[states, choice]
        if 0 < beam < t.numel():
            # A history dominated at the same state can never improve an
            # additive future cost. Break equal-cost ranks by state index.
            order = costs.argsort(dim=1, stable=True)
            costs.scatter_(1, order[:, beam:], torch.inf)

    path = torch.empty((batch, length), dtype=torch.uint8, device=t.device)
    groups = torch.arange(batch, device=t.device)
    state = costs.argmin(dim=1)
    for pos in reversed(range(length)):
        path[:, pos] = state & 3
        state = history[pos, groups, state].long()
    return path


class TrellisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    @unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), 'ROCm GPU required')
    def test_device_batch_boundaries(self):
        # A production-width synthetic matrix spans several encoder/decoder
        # batches. Its boundary rows must decode like the smaller CPU oracle.
        rng=torch.Generator().manual_seed(7)
        w=torch.randint(-3,4,(768,4096),generator=rng).float()
        x=torch.ones(1,4096)
        for k in (6,8,12):
            t=torch.arange(1<<k).remainder(7).float()-3
            batch=p2._encode_batch_size(1<<k,0)
            rows=[0,batch//64-1,batch//64,767]
            packed=encode(w.cuda(),x.cuda(),t.cuda())
            actual=decode(packed,*w.shape,t.cuda())[rows].cpu()
            expected=decode(encode(w[rows],x,t),len(rows),4096,t)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_paths_match_previous_search(self):
        generator = torch.Generator().manual_seed(19)
        weights = torch.randn(7, 64, generator=generator)
        diagonal = torch.randint(0, 5, weights.shape, generator=generator).float()
        scales = torch.rand(7, generator=generator)
        for k in (6, 8, 12):
            for t in (table(k, 19, "cpu"), torch.arange(1 << k).remainder(5).float()):
                for beam in (0, 1, 7, 32, len(t), len(t) + 1):
                    with self.subTest(k=k, beam=beam):
                        expected = _reference_paths(weights, diagonal, scales, t, beam)
                        self.assertTrue(torch.equal(_paths(weights, diagonal, scales, t, beam), expected))

    def test_batch_budget_and_loop_count(self):
        groups = 96 * p2.CHUNK
        for states in (64, 256, 4096):
            for beam in (0, 8):
                size = p2._encode_batch_size(states, beam)
                per_group = p2._path_workspace_per_group(states, beam)
                self.assertLessEqual(size * per_group, p2.ENCODE_WORKSPACE_BYTES)
                self.assertGreater((size + 1) * per_group, p2.ENCODE_WORKSPACE_BYTES)
                self.assertLessEqual((groups + size - 1) // size, 128 if states==4096 else 8)

    def test_encode_across_batch_boundaries(self):
        generator = torch.Generator().manual_seed(20)
        weights = torch.randn(3, 128, generator=generator)
        x = torch.randn(4, 128, generator=generator)
        t = table(8, 20, "cpu")
        for beam in (0, 8):
            with patch.object(p2, "_paths", _reference_paths):
                expected = encode(weights, x, t, beam)
            # Uneven partition cuts across matrix rows and leaves a short tail.
            with patch.object(p2, "_encode_batch_size", return_value=5):
                self.assertEqual(encode(weights, x, t, beam), expected)

    def test_exact_against_exhaustive(self):
        symbols = torch.tensor(list(itertools.product(range(4), repeat=8)))
        weights = torch.randn(2, 8, generator=torch.Generator().manual_seed(7))
        diagonal = torch.stack((torch.ones(8), torch.arange(1, 9)))
        scales = torch.tensor([1.0, 0.5])
        for k in (6, 8, 12):
            t = table(k, 21, "cpu")
            state = torch.zeros(len(symbols), dtype=torch.long)
            visited = []
            for code in symbols.T:
                state = ((state << 2) | code) & (len(t) - 1)
                visited.append(state)
            values = t[torch.stack(visited, dim=1)]
            for row, path in enumerate(_paths(weights, diagonal, scales, t)):
                costs = ((weights[row] - scales[row] * values).square() * diagonal[row]).sum(1)
                torch.testing.assert_close(costs[(symbols == path).all(1)][0], costs.min())

    def test_4096_rollover_and_gaussian_fit(self):
        # All symbol pairs set reaches state 4095 at the sixth weight.
        t=torch.arange(4096,dtype=torch.float32)
        blob=bytes([255])*32+struct.pack('<ee',1.,.5)
        expected=torch.tensor([3,15,63,255,1023]+[4095]*59,dtype=torch.float32)
        torch.testing.assert_close(decode(blob,1,128,t)[0],torch.cat([expected,expected*.5]))
        for k in (6,12):
            trained=table(k,7,'cpu',1)
            self.assertTrue(torch.isfinite(trained).all())
            self.assertFalse(torch.equal(trained,table(k,7,'cpu')))
            self.assertTrue(torch.equal(trained,table(k,7,'cpu',1)))

    def test_ties_and_beam_bounds(self):
        weights = torch.randn(2, 64, generator=torch.Generator().manual_seed(8))
        diag = torch.ones_like(weights)
        scales = torch.ones(2)
        ties = _paths(weights, diag, scales, torch.zeros(64))
        self.assertEqual(ties.count_nonzero().item(), 0)
        t = table(6, 7, "cpu")
        exact = _paths(weights, diag, scales, t)
        self.assertTrue(torch.equal(exact, _paths(weights, diag, scales, t, 128)))
        # Isotropic calibration preserves the ordering of unweighted costs.
        x = torch.eye(64)
        exact_cost = (weights - decode(encode(weights, x, t), 2, 64, t)).square().sum()
        for beam in (8, 32, 128):
            cost = (weights - decode(encode(weights, x, t, beam), 2, 64, t)).square().sum()
            self.assertGreaterEqual(cost.item(), exact_cost.item() - 1e-5)

    def test_layout_and_reset(self):
        t = torch.arange(64, dtype=torch.float32)
        blob = bytes([0x39] * 32) + struct.pack("<ee", 1.0, 2.0)
        decoded = decode(blob, 1, 128, t)
        # 0x39 corresponds to symbols 1, 2, 3, 0.
        self.assertEqual(decoded[0, :5].tolist(), [1.0, 6.0, 27.0, 44.0, 49.0])
        self.assertEqual(decoded[0, 64:69].tolist(), [2.0, 12.0, 54.0, 88.0, 98.0])
        self.assertEqual(len(encode(decoded, torch.empty(0, 128), t)), len(blob))
        with self.assertRaises(ValueError):
            decode(blob[:-1], 1, 128, t)


    def test_rerank_keeps_best_complete_rows(self):
        t = table(8, 24, "cpu")
        x = torch.randn(4, 64, generator=torch.Generator().manual_seed(7))
        source_a = torch.ones(2, 64)
        source_b = -2 * source_a
        a, b = [encode(source, x, t) for source in (source_a, source_b)]
        qa, qb = [decode(blob, 2, 64, t) for blob in (a, b)]
        target = torch.stack((qa[0], qb[1]))
        torch.testing.assert_close(decode(rerank(target, x, t, [a, b]), 2, 64, t), target)
        self.assertEqual(rerank(target, x[:0], t, [a, b]), a)
        with self.assertRaises(ValueError):
            encode(target, x * torch.nan, t)


    def test_fit_table_fixed_path(self):
        t = table(6, 24, "cpu")
        x = torch.eye(64)
        # All zero symbols visit state 0. With scale 2 and target 6,
        # only state 0 changes, to 3.
        blob = bytes(16) + struct.pack("<e", 2)
        w = torch.full((1, 64), 6.0)
        fitted = fit_table(w, x, t, blob)
        torch.testing.assert_close(fitted[1:], t[1:])
        torch.testing.assert_close(fitted[0], torch.tensor(3.0))
        torch.testing.assert_close(decode(blob, 1, 64, fitted), w)
        torch.testing.assert_close(fit_table(w, x[:0], t, blob), t)

if __name__ == "__main__":
    unittest.main()
