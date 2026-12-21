import unittest
from types import SimpleNamespace
import numpy as np
import torch
from evaluation.granite_stream_eval import score


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        layer = torch.nn.Module()
        layer.block_sparse_moe = torch.nn.Module()
        layer.block_sparse_moe.output_linear = torch.nn.Linear(3, 3, bias=False)
        self.model.layers = torch.nn.ModuleList([layer])

    def forward(self, input_ids, use_cache=False):
        w = self.model.layers[0].block_sparse_moe.output_linear.weight
        return SimpleNamespace(logits=torch.nn.functional.one_hot(input_ids % 3, 3).float() @ w)


class StreamTests(unittest.TestCase):
    def setup_model(self):
        model = Toy()
        layer = model.model.layers[0].block_sparse_moe.output_linear
        original = layer.weight
        weights = {k: original.detach().clone() for k in ('base','independent','joint','random','shuffled')}
        weights['joint'] *= 0
        ids = np.zeros((2,128), dtype=np.int64)
        valid = np.zeros_like(ids, dtype=bool)
        valid[0,:2] = True
        valid[1,:4] = True
        return model, layer, original, weights, (ids, valid, np.array([0,1]))

    def test_mask_and_restore(self):
        model, layer, original, weights, batch = self.setup_model()
        result = score(model, weights, iter([batch]), 2)
        self.assertIs(layer.weight, original)
        self.assertEqual(result['base'], [0., 0.])
        self.assertGreater(result['joint'][0], 0)
        self.assertAlmostEqual(*result['joint'], places=6)

    def test_invalid_and_restore(self):
        model, layer, original, weights, batch = self.setup_model()
        weights['joint'] = torch.zeros(2,3)
        with self.assertRaises(ValueError):
            score(model, weights, iter([batch]), 2)
        self.assertIs(layer.weight, original)
        model, layer, original, weights, batch = self.setup_model()
        with self.assertRaises(ValueError):
            score(model, weights, iter([batch]), 3)
        self.assertIs(layer.weight, original)

    def test_forward_failure_restores(self):
        model, layer, original, weights, batch = self.setup_model()
        original_forward = model.forward
        calls = 0

        def fail_on_candidate(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 3:
                raise RuntimeError("synthetic failure")
            return original_forward(*args, **kwargs)

        model.forward = fail_on_candidate
        with self.assertRaises(RuntimeError):
            score(model, weights, iter([batch]), 2)
        self.assertIs(layer.weight, original)
