import unittest

import numpy as np
import torch

from evaluation.ember_joint import joint_bmm, fold_rows


class JointTests(unittest.TestCase):
    def test_teacher_binding(self):
        from evaluation.ember_joint import same_teacher
        meta = dict(seed=1, ids="i", tokens=3, weights="w", source="s",
                    pool="p", hidden="h", seconds=4)
        self.assertTrue(same_teacher(dict(meta, seconds=17), meta))
        self.assertFalse(same_teacher(dict(meta, hidden="stale"), meta))

    def test_mixture_gradients(self):
        # Two tokens, two experts, deliberately different dispatch order.
        torch.manual_seed(217)
        x = torch.randn(2, 4, dtype=torch.float64, requires_grad=True)
        weights = [torch.randn(2, m, n, dtype=x.dtype)
                   for m,n in [(4,3), (4,3), (3,4)]]
        gains = torch.ones(2,10,dtype=x.dtype,requires_grad=True)
        expert = torch.tensor([0,0,1,1])
        tok = torch.tensor([1,0,0,1])
        pos = torch.tensor([0,1,0,1])
        coeff = torch.tensor([[.3,.7],[.6,.4]],dtype=x.dtype)

        def predict(a,b):
            out = joint_bmm(a[tok],expert,pos,3,weights,b)
            return torch.zeros_like(a).index_add(0,tok,out*coeff[tok,expert,None])

        def reference():
            outputs = []
            for i in range(2):
                g,u,d = gains[i].split((3,3,4))
                y = torch.nn.functional.silu((x @ weights[0][i])*g) * ((x @ weights[1][i])*u)
                outputs.append(((y @ weights[2][i])*d)*coeff[:,i,None])
            return sum(outputs)

        torch.testing.assert_close(predict(x,gains),reference())
        self.assertTrue(torch.autograd.gradcheck(predict,(x,gains)))
        grad, = torch.autograd.grad(predict(x,gains).square().sum(),gains)
        for part in grad.split((3,3,4),dim=1):
            self.assertGreater(part.norm(),0.)

    def test_fold_and_code_identity(self):
        blocks = np.arange(72,dtype='u1').reshape(2,2,18)
        blocks[:,:,:2] = np.array([[1.,2.],[-.5,0]],'<f2').view('u1').reshape(2,2,2)
        old = blocks.copy()
        fold_rows(blocks.reshape(2,-1), np.array([1.125,.875],'f'), high=True)
        np.testing.assert_array_equal(blocks[:,:,2:],old[:,:,2:])
        np.testing.assert_array_equal(blocks[:,:,:2].copy().view('<f2').squeeze(-1),
                                      [[1.125,2.25],[-.4375,0.]])

    def test_invalid_export(self):
        for gain in (0., 1.21, float("nan")):
            with self.assertRaises(ValueError):
                fold_rows(np.ones((1,18),'u1'),np.array([gain]),high=False)
        for val in (-1.,0.,65504.):
            a = np.zeros((1,18),'u1')
            a[0,:2] = np.array([val],'<f2').view('u1')
            with self.assertRaises(ValueError):
                fold_rows(a,np.array([1.2]),high=False)
