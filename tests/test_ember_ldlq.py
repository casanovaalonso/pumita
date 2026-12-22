import unittest
import torch
from evaluation.ember_ldlq import collect, routed_rows


class Routed(unittest.TestCase):
    def test_scatter_and_grams(self):
        torch.manual_seed(7)
        x = torch.randn(6, 8)
        ids = torch.tensor([[2,1],[0,2],[1,2],[0,1],[1,0],[2,1]])
        gates = torch.rand(6, 2)
        gate, up = torch.randn(2, 3, 8, 4)
        counts = torch.zeros(3, dtype=torch.long)
        first = torch.zeros(3,8,8)
        last = torch.zeros(3,4,4)
        for sl in (slice(0,2), slice(2,None)):
            collect(x[sl], ids[sl], gate, up, counts, first, last)
        for e, (rows, coeff) in enumerate(routed_rows(x, ids, gates, 3)):
            i, j = torch.where(ids == e)
            torch.testing.assert_close(rows, x[i])
            torch.testing.assert_close(coeff, gates[i,j])
            self.assertEqual(len(i), counts[e].item())
            h = torch.nn.functional.silu(rows @ gate[e]) * (rows @ up[e])
            torch.testing.assert_close(first[e], rows.T @ rows)
            torch.testing.assert_close(last[e], h.T @ h, rtol=2e-5, atol=1e-5)

    def test_nonlinear_cost(self):
        from evaluation.ember_ldlq import output_error, select
        x = torch.eye(2)
        gates = torch.tensor([.1, .9])
        w = (x, x, x)
        q = (x, x, torch.zeros_like(x))
        self.assertAlmostEqual(output_error(x, gates, w, q), .82 * torch.sigmoid(torch.tensor(1.)).item()**2, places=6)
        self.assertEqual(output_error(x, gates, w, w), 0)
        self.assertEqual(select([3,5,6,2,4,9]), [5,2])
        self.assertEqual(select([-1]*6), [])
        self.assertEqual(len(select([1]*736)), 248)

    def test_precision_policy(self):
        from evaluation.ember_ldlq import policy
        self.assertEqual(policy("engram.tables.1", (100, 40)), "row4")
        self.assertEqual(policy("blocks.1.ffn.w_gate", (32,1024,512)), "expert")
        self.assertEqual(policy("blocks.1.ffn.router.weight", (32,1024)), "raw")
        self.assertEqual(policy("blocks.1.ffn.shared.down.weight", (1024,768)), "q8")
        self.assertEqual(policy("engram.canon", (65536,)), "raw")
        self.assertEqual(policy("lm_head.weight", (65536,1024)), "q8")
