import unittest
import itertools

import torch
from evaluation.ember_rco import tangent, retract, advance, draw, parallel_kda


class RcoTests(unittest.TestCase):
    def test_matched_payload(self):
        from evaluation.ember_rco import check_payload
        import numpy as np

        class Archive(dict):
            get_tensor = dict.__getitem__

        def pack(promoted):
            result = Archive(table=np.array([5], dtype="u1"))
            for e in range(3):
                for proj in ("gate", "up", "down"):
                    result[f"blocks.1.ffn.w_{proj}.{e}"] = np.zeros(
                        2 if e == promoted else 1, dtype="u1")
            return result

        base = pack(0)
        check_payload(base, pack(1), {0}, {1})
        for key in ("table", "blocks.1.ffn.w_gate.2", "blocks.1.ffn.w_down.1"):
            altered = pack(1)
            altered[key] = np.array([4], dtype="u1")
            with self.assertRaises(ValueError):
                check_payload(base, altered, {0}, {1})
        with self.assertRaises(ValueError):
            check_payload(base, base, {0}, {1})

    def test_budget(self):
        z = torch.tensor([-12., 3., 1., 5., -4.], dtype=torch.float64)
        z = retract(z, 2)
        m = v = torch.zeros_like(z)
        for t in range(1, 21):
            p = z.sigmoid()
            normal = p * (1-p)
            self.assertAlmostEqual(p.sum().item(), 2., places=10)
            self.assertAlmostEqual((normal @ m).item(), 0., places=10)
            g = torch.arange(len(z), dtype=z.dtype)
            self.assertAlmostEqual((normal @ tangent(z, g)).item(), 0., places=10)
            z, m, v = advance(z, g, m, v, t, 2, .1)
        for bad in [0, len(z)]:
            with self.assertRaises(ValueError):
                retract(z, bad)

    def test_exact_choice_and_gradient(self):
        z = torch.tensor([2., 1., 3., -1.], dtype=torch.float64, requires_grad=True)
        noise = torch.tensor([-.2, .9, -.1, .2], dtype=z.dtype)
        mask = draw(z, noise, 2, .8)
        self.assertEqual(mask.sum(), 2)
        self.assertTrue(((mask == 0) | (mask == 1)).all())
        scores = z.detach() + noise
        self.assertAlmostEqual((mask @ scores).item(),
                               max(sum(scores[i].item() for i in pair)
                                   for pair in itertools.combinations(range(4), 2)))
        mask.sum().backward()
        p = (scores / .8).sigmoid()
        torch.testing.assert_close(z.grad, p*(1-p)/.8)

    def test_saturated(self):
        x = torch.tensor([-1000., 1000.], dtype=torch.float64)
        torch.testing.assert_close(tangent(x, torch.ones_like(x)), torch.zeros_like(x))

    def test_recurrence_and_gradients(self):
        torch.manual_seed(2026)
        for length in (1, 7, 32):
            q, k, v, g = [torch.randn(2,length,2,4, dtype=torch.float64).requires_grad_() for _ in range(4)]
            k = torch.nn.functional.normalize(k, dim=-1)
            g = -g.exp()
            b = torch.rand(2,length,2, dtype=torch.float64, requires_grad=True)
            args = (q,k,v,g,b)
            s = torch.zeros(2,2,4,4, dtype=q.dtype)
            out = []
            for t in range(length):
                s = s * g[:,t].exp().unsqueeze(-1)
                diff = v[:,t] - (k[:,t,:, :,None] * s).sum(-2)
                s = s + (k[:,t] * b[:,t,:,None]).unsqueeze(-1) * diff.unsqueeze(-2)
                out.append((q[:,t,:,:,None] * s).sum(-2) / 2)
            ref = torch.stack(out, 1)
            got = parallel_kda(*args)
            torch.testing.assert_close(got, ref)
            w = torch.randn_like(got)
            for x,y in zip(torch.autograd.grad(got,args,w), torch.autograd.grad(ref,args,w)):
                torch.testing.assert_close(x,y)

    def test_scaled_linear(self):
        from evaluation.ember_rco import scaled_bmm
        codes = torch.randint(-8, 8, (3, 5, 2, 32), dtype=torch.int8)
        scales = torch.rand(3, 5, 2, 1)
        x = torch.randn(3, 8, 64, requires_grad=True)
        reference = x @ (codes.float() * scales).flatten(2).transpose(1,2)
        actual = scaled_bmm(x, codes, scales)
        torch.testing.assert_close(actual, reference)
        dy = torch.randn_like(reference)
        torch.testing.assert_close(torch.autograd.grad(actual, x, dy)[0],
                                   torch.autograd.grad(reference, x, dy)[0])

    def test_final_allocation(self):
        from evaluation.ember_rco import final_mask
        z = retract(torch.linspace(-2,2,736,dtype=torch.float64),248)
        x = dict(step=960, logits=z.tolist(), promoted=list(range(488,736)),
                 trace=[[.01, .1, 1.e-14]]*960)
        self.assertEqual(len(final_mask(x)), 248)
        for override in (dict(step=920), dict(promoted=[0]*248), dict(logits=[0.]*736),
                         dict(trace=[[.01,.1,.02]]*960)):
            with self.assertRaises(ValueError):
                final_mask({**x, **override})

    def test_teacher_binding(self):
        from evaluation.ember_rco import check_teacher
        meta = dict(seed=20261223, tokens=276480, pool="fit", source="rev", weights="w", ids="a")
        check_teacher(meta, "fit", "rev", "w", "a")
        for key in meta:
            with self.assertRaises(ValueError):
                check_teacher({**meta, key: None}, "fit", "rev", "w", "a")
