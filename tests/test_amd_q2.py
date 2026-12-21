import unittest
import torch
from tools.amd_q2 import quantize,decode,pack,objective

class TestQ2(unittest.TestCase):
    def test_rotation(self):
        from tools.amd_q2 import rotate
        x=torch.randn(8,768)
        torch.testing.assert_close(rotate(x)@rotate(x).T,x@x.T,rtol=2e-5,atol=5e-5)
    def test_roundtrip(self):
        torch.manual_seed(42)
        w=torch.randn(11,128)
        x=torch.randn(20,128)
        for t in (w,w*0):
            initial,chosen=quantize(t,x,4)
            self.assertLessEqual(objective(t-chosen[0],x),objective(t-initial[0],x)+1e-6)
            for q,s in (initial,chosen):
                b=pack(q,s)
                self.assertEqual(len(b),11*36)
                torch.testing.assert_close(decode(b,11,128),q,rtol=0,atol=0)
        self.assertFalse(torch.equal(quantize(w,x,4)[0][0],quantize(w,x,4)[1][0]))

    def test_empty(self):
        w=torch.randn(10,64)
        a,b=quantize(w,torch.empty(0,64),4)
        torch.testing.assert_close(a[0],b[0])
