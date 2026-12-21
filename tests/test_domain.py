import unittest
import torch

class Domain(unittest.TestCase):
    def test_patch_portability(self):
        from experiments.domain.controls import restore
        import hashlib,zlib
        digest=hashlib.sha256(b'ABC').hexdigest()
        self.assertEqual(restore(b'abc',zlib.compress(b'   '),digest),b'ABC')
        with self.assertRaises(ValueError): restore(b'abd',zlib.compress(b'   '),digest)
    def test_paired(self):
        from experiments.domain.report import paired
        self.assertEqual(paired([1.,2.,3.],[0.,1.,2.])['ci95'],[1.,1.])
        with self.assertRaises(ValueError): paired([1.],[])
    def test_patch_bits(self):
        from experiments.domain.audit import edits
        x=torch.zeros((3,8),dtype=torch.uint8)
        y=x.clone()
        y[1,3]=128
        y[1,4]=1
        self.assertEqual(edits(x,y),(1,2))
        y[1,4]=3
        with self.assertRaises(ValueError): edits(x,y)
    def test_wide(self):
        from experiments.domain.search import boundaries
        for width in (768,4096):
            c=boundaries(width,True)[:16]
            self.assertEqual(len(set(c)),16)
            self.assertGreater(max(c),width*1.8)
            self.assertLess(min(c),width*.2)
            self.assertTrue(all(0<x<width*2 and x%32==0 for x in c))
    def test_patch(self):
        from experiments.domain.evaluate import Bank
        import io
        raw=io.BytesIO(b'abcdefgh')
        bank=Bank(raw,4,{1:b'abcd'})
        buffer=bytearray(4)
        bank.seek(4)
        self.assertEqual(bank.readinto(buffer),4)
        self.assertEqual(buffer,b'abcd')
        self.assertEqual(raw.getvalue(),b'abcdefgh')
        with self.assertRaises(ValueError): bank.seek(3)
        with self.assertRaises(ValueError): Bank(raw,4,{0:b'bad'})
    def test_interactions(self):
        from experiments.domain.block import interactions
        x=torch.tensor([[1.,2.]])
        a,b,c=interactions([x,-x])
        self.assertEqual((a,b,c),(10.,-10.,0.))
        from experiments.domain.moments import samples
        with self.assertRaises(ValueError):
            samples([{'split':'cal'},{'split':'test'}],0,None)
    def test_trellis(self):
        from experiments.domain.search import mutate,states,window,score
        torch.manual_seed(42)
        raw=torch.randint(0,256,(3,16),dtype=torch.uint8)
        x=states(raw)
        r=mutate(raw,32,torch.tensor([0,24,0]))
        self.assertEqual(int((raw!=r).sum()),2)
        self.assertTrue(torch.equal(raw[[0,2]],r[[0,2]]))
        idx,new=window(raw,32,torch.tensor([24]))
        torch.testing.assert_close(states(r)[1,idx],new[1,0])
        a=torch.randn(3,64,dtype=torch.double)
        v=torch.randn(15,64,dtype=torch.double)
        d=torch.randn(3,8,len(idx),dtype=torch.double)
        b=a[:,None,:].expand(-1,8,-1).clone()
        b[:,:,idx]-=d
        direct=(b@v.T).square().sum(-1)-(a@v.T).square().sum(-1,keepdim=True)
        torch.testing.assert_close(score(a,v,a@v.T,idx,d),direct,atol=1e-10,rtol=1e-10)
    def test_moments(self):
        from experiments.domain.moments import moment,spectrum
        x=torch.tensor([[3.,3.],[1.,-1.]],dtype=torch.double)
        vals=[(x,torch.ones(2),2)]
        h=moment(vals)
        torch.testing.assert_close(h,x.new_tensor([[5.,4.],[4.,5.]]))
        y=2*torch.eye(2,dtype=torch.double)
        g=x.new_tensor([.8,.2])
        torch.testing.assert_close(moment([(y,g,2)]),x.new_tensor([[1.28,0],[0,.08]]))
        torch.testing.assert_close(moment([(y,torch.ones_like(g),2)]),y)
        self.assertIsNone(moment([(x[:0],g[:0],4)]))
        self.assertIsNone(moment([(x,g*0,2)]))
        torch.testing.assert_close(moment([(x[:1],g[:1],1),(x[:0],g[:0],3),(x[1:],g[1:],1)]),moment([(x,g,5)]))
        e=x.new_tensor([.4,-.3])
        self.assertAlmostEqual(float(e@h@e),float((x@e).square().mean()),10)
        self.assertEqual(float(moment([(x*0+1,g*0+1,2)])[0,0]),1.)
        p=torch.linalg.eigh(h).eigenvectors
        torch.testing.assert_close((p.T@e)**2,((-p).T@e)**2)
        torch.testing.assert_close((p@p.T),torch.eye(2,dtype=torch.double))
        self.assertAlmostEqual(float(e@h@e),float((e@p)@(p.T@h@p)@(p.T@e)),10)
        self.assertEqual(spectrum(x,g,x,g,2)['k99'],1)
        self.assertEqual(spectrum(x,g,x,g,2)['k999'],2)
    def test_trace(self):
        from experiments.domain.trace import check
        ids=torch.arange(10).repeat(3,1)
        g=torch.full((3,10),.316)
        z=torch.ones(3,768)
        check(z,ids,g)
        for bad in [(z.T,ids,g),(z,ids*0,g),(z,ids,g*0),(z*float('nan'),ids,g),(z,ids+512,g)]:
            with self.assertRaises(ValueError): check(*bad)
