import unittest
import torch
from tools.amd_q2 import activation,quantize,pack,decode,objective,rotate
from tools.p1 import Search,expert,optimize


class P1(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(321)
        self.w=torch.randn(11,128)
        self.x=torch.randn(7,128)
        self.g=torch.linspace(.1,.8,7)

    def test_exact_control(self):
        for steps in (0,4,8,16,32):
            pair=optimize(self.w,self.x,self.g,Search(steps))
            self.assertEqual(pack(*pair),pack(*quantize(self.w,self.x,steps)[1]))

    def test_one_move_by_enumeration(self):
        w=self.w[0:1]
        q,s=quantize(w,self.x,0)[0]
        candidates=[q]
        for j in range(q.shape[1]):
            scale=s[0,j//64,0]
            for sign in (-1,1):
                change=q.clone()
                change[0,j]+=2*scale*sign
                if change[0,j].abs()<=3*scale:
                    candidates.append(change)
        best=min(candidates,key=lambda v:objective(w-v,self.x))
        got,_=optimize(w,self.x,self.g,Search(1))
        torch.testing.assert_close(best,got,rtol=0,atol=0)

    def test_combination_and_empty(self):
        for weighted in (True,False):
            initial=quantize(self.w,self.x,0)[0]
            for x,g in ((self.x,self.g),(self.x[:0],self.g[:0])):
                t=x*g[:,None] if weighted else x
                q,s=optimize(self.w,x,g,Search(4,1,1,weighted))
                self.assertLessEqual(objective(self.w-q,t),objective(self.w-initial[0],t))
                torch.testing.assert_close(decode(pack(q,s),*q.shape),q,rtol=0,atol=0)
                if not len(x):
                    self.assertEqual(pack(q,s),pack(*initial))

    def test_w2_original_unweighted_activation(self):
        up=torch.randn(64,128)
        down=torch.randn(128,64)
        _,result=expert(up,down,self.x,self.g,Search(router=True))
        h=activation(self.x@up.T)
        expected=quantize(rotate(down),rotate(h)*self.g[:,None],4)[1]
        self.assertEqual(pack(*result),pack(*expected))
