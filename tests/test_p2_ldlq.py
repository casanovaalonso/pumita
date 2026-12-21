import unittest

import torch

from tools import p2


class BlockLDLQ(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        gen = torch.Generator().manual_seed(971)
        self.x = torch.randn(26, 192, generator=gen)
        self.w = torch.randn(7, 192, generator=gen)
        x = self.x.double()
        self.h = x.T @ x
        self.h.diagonal().add_(.1 * self.h.diagonal().mean())

    def test_schur_complements_and_identity_blocks(self):
        lower, diagonal = p2._block_ldl(self.x)
        lower = lower.double()
        blocks = []
        for i in range(0, 192, 64):
            s = slice(i,i+64)
            torch.testing.assert_close(lower[s,s],torch.eye(64,dtype=torch.double))
            self.assertFalse(lower[s,i+64:].any())
            schur = self.h[s,s]
            if i:
                schur = schur - self.h[s,:i] @ torch.linalg.solve(self.h[:i,:i], self.h[:i,s])
            blocks.append(schur)
            torch.testing.assert_close(schur.diagonal().float(),diagonal[i//64])
        torch.testing.assert_close(lower @ torch.block_diag(*blocks) @ lower.T,
                                   self.h,atol=5e-6,rtol=1e-6)

    def test_equivalent_to_resolving_free_columns(self):
        # Independently solve the dense quadratic with the already encoded
        # suffix held fixed. This catches reversing the sign or traversal.
        t = p2.table(12,7,'cpu')
        blob = p2.encode(self.w,self.x,t,ldlq=True)
        plain = p2.encode(self.w,self.x,t)
        self.assertNotEqual(blob,plain)
        n = self.w.numel()//4
        self.assertEqual(blob[n:],plain[n:])
        q = p2.decode(blob,*self.w.shape,t)
        for end in (192,128,64):
            s = slice(end-64,end)
            delta = (self.w[:,end:]-q[:,end:]).double()
            correction = torch.linalg.solve(self.h[:end,:end], self.h[:end,end:] @ delta.T).T
            target = self.w[:,s] + correction[:,s].float()
            D = torch.linalg.inv(torch.linalg.inv(self.h[:end,:end])[s,s])
            scale = self.w[:,s].square().mean(1).sqrt().half().float()
            path = p2._paths(target,D.diagonal().float().expand_as(target),scale,t)
            expected = t[p2._states(path,12)] * scale[:,None]
            torch.testing.assert_close(q[:,s],expected,atol=0,rtol=0)

    def test_empty_zero_and_identity(self):
        t = p2.table(12,7,'cpu')
        for x in (self.x[:0],self.x*0,torch.eye(192)):
            self.assertEqual(p2.encode(self.w,x,t,ldlq=True),p2.encode(self.w,x,t))

    @unittest.skipUnless(torch.cuda.is_available(),'GPU required')
    def test_gpu_matches_cpu(self):
        t = p2.table(12,7,'cpu')
        self.assertEqual(p2.encode(self.w,self.x,t,ldlq=True),
                         p2.encode(self.w.cuda(),self.x.cuda(),t.cuda(),ldlq=True))
