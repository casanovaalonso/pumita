import json
import math
import unittest

import torch

from tools.amd_q2 import activation, rotate
from tools.lab7_score import metrics, mix


class TestLab7Score(unittest.TestCase):
    def test_packed_and_original_match_gate_weighted_reference(self):
        rng = torch.Generator().manual_seed(7)
        z = torch.randn(4, 64, generator=rng)
        ids = torch.tensor([[511, 0], [0, 0], [511, 1], [1, 511]])
        g = torch.tensor([[.2, .8], [.1, .9], [0, .4], [.7, .3]])
        weights = {
            i: (torch.randn(128, 64, generator=rng), torch.randn(64, 128, generator=rng))
            for i in (0, 1, 511)
        }
        packed = {i: (rotate(w1), rotate(w2)) for i, (w1, w2) in weights.items()}
        ref = torch.zeros_like(z)
        for token, experts in enumerate(ids.tolist()):
            for slot, expert in enumerate(experts):
                w1, w2 = weights[expert]
                ref[token] += g[token, slot] * (activation(z[token] @ w1.T) @ w2.T)

        torch.testing.assert_close(mix((z, ids, g), weights.__getitem__, 'cpu', packed=False),
                                   ref, rtol=2e-5, atol=2e-3)
        torch.testing.assert_close(mix((z, ids, g), packed.__getitem__, 'cpu', packed=True),
                                   ref, rtol=2e-5, atol=2e-3)

    def test_document_and_domain_metrics_pool_squared_errors(self):
        ref = torch.tensor([[3., 0.], [0., 4.], [0., 0.], [0., 12.]])
        pred = torch.tensor([[0., 0.], [0., 4.], [0., 0.], [0., 6.]])
        docs = [dict(id='a', domain='code', tokens=[1]),
                dict(id='b', domain='general', tokens=[2, 3]),
                dict(id='c', domain='code', tokens=[4])]
        scores = metrics(ref, pred, docs)
        self.assertAlmostEqual(scores['relative_l2'], math.sqrt(45 / 169))
        self.assertAlmostEqual(scores['cosine'], 88 / (13 * math.sqrt(52)))
        self.assertEqual(scores['mse'], 45 / 8)
        self.assertEqual(scores['per_doc']['a']['relative_l2'], 1.0)
        self.assertIsNone(scores['per_doc']['a']['cosine'])
        self.assertEqual(scores['per_domain']['general']['mse'], 0.0)
        self.assertAlmostEqual(scores['per_domain']['code']['relative_l2'], math.sqrt(45 / 153))
        json.dumps(scores, allow_nan=False)
        with self.assertRaisesRegex(ValueError, 'cover'):
            metrics(ref, pred, docs[:-1])


if __name__ == '__main__':
    unittest.main()
