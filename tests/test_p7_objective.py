import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import p5
import p7_lab as lab
from p7_objective import Candidates, project, pullback


class Projected(unittest.TestCase):
    def test_pullback_matches_autograd(self):
        rng=torch.Generator().manual_seed(7)
        rand=lambda *n:torch.randn(*n,generator=rng,dtype=torch.double)
        y=rand(7,8).requires_grad_()
        ref=rand(7,8)
        norm,up=rand(8),rand(24,8)
        def direct(x):
            return torch.nn.functional.rms_norm(x,(8,),weight=norm,eps=1e-5)@up.T
        torch.testing.assert_close(project(y,(norm,up)),direct(y))
        expected,=torch.autograd.grad(.5*(direct(y)-direct(ref)).square().sum(),y)
        grad,scale=pullback(y,ref,(norm,up))
        torch.testing.assert_close(grad,expected)
        self.assertTrue((scale>0).all())

    def test_direction_beats_magnitude_with_other_routes(self):
        ref=torch.tensor([[1.,0.]])
        others=torch.tensor([[0.,.5]])
        proj=(torch.ones(2),torch.eye(2))
        obj=Candidates(ref,others,torch.tensor([[.5]]),proj)
        radial=torch.tensor([[1.,-1.]])
        tilted=torch.tensor([[2.,-.8]])
        self.assertGreater(lab.loss(obj.mixture(radial),ref),lab.loss(obj.mixture(tilted),ref))
        self.assertLess(obj.score(radial),obj.score(tilted))
        def proposals(*args):
            yield 'tilted',obj.mixture(tilted)-ref
        choices,_=p5.compensate(torch.tensor([[0]]),torch.ones(1,1),
            {0:obj.mixture(radial)-ref},proposals,
            row_loss=lambda a,d:lab.projected_error(ref[a],d,proj))
        self.assertIsNone(choices[0])

    @torch.inference_mode()
    def exercise(self,device):
        rng=torch.Generator().manual_seed(25)
        rand=lambda *n:torch.randn(*n,generator=rng)
        shapes=((128,64),(64,128))
        weights=[tuple((rand(*s)*.12).to(device) for s in shapes) for _ in range(4)]
        cal=(rand(6,64),torch.tensor([[0,1],[0,2],[1,2]]*2),rand(6,2).softmax(1))
        proj=(rand(64),rand(192,64))
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def build(name,r,mix=None,pending=None):
                folder=root/name
                folder.mkdir()
                meta=lab.build(folder,cal,weights.__getitem__,r,device,'case',shapes=shapes,
                               count=4,mixture=mix,checkpoint=pending)
                out=lab.replay(folder,cal,device,meta)
                if mix is not None:
                    check=lab.read(folder/'audit.json')['projected_sse']
                    direct=lab.loss(project(out,proj),project(mix.reference.cpu(),proj))
                    self.assertAlmostEqual(direct,check['final'],delta=1e-5*direct)
                return meta,out
            _,h64=build('base',lab.Recipe())
            mix=lab.calibration_mixture(cal,weights.__getitem__,root/'base/experts.bin',
                                        proj,device,shapes,4)
            torch.testing.assert_close(h64,mix.initial.cpu())
            r=lab.Recipe(rotations=4,permute=True,sweeps=1,kernel_budget=2)
            first,_=build('first',r,mix,root/'records')
            second,_=build('second',r,mix,root/'records')
            self.assertEqual(second['reused_experts'],4)
            self.assertEqual(first['bank'],second['bank'])
            self.assertEqual(first['audit'],second['audit'])
            build('trellis',lab.Recipe(w2_bits=6,rotations=4,permute=True,
                  kernel_budget=2,sweeps=1),mix)
            build('trellis4096',lab.Recipe(w1_bits=12,w2_bits=12,gaussian_steps=1),mix)
            build('ldlq4096',lab.Recipe(w1_bits=12,w2_bits=12,gaussian_steps=1,ldlq=True),mix)
            mix.projection[0].add_(1.)
            with self.assertRaisesRegex(ValueError,'another run'):
                build('invalid',r,mix,root/'records')

    def test_cpu(self):
        self.exercise('cpu')

    @unittest.skipUnless(torch.cuda.is_available(),'No accelerator')
    def test_gpu(self):
        self.exercise('cuda')

    def test_published_order_is_projected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            rows=[dict(key='control',metrics=dict(relative_l2=.2),projected=dict(relative_l2=.2)),
                  dict(key='worse',metrics=dict(relative_l2=.1),projected=dict(relative_l2=.3))]
            lab.publish(root,rows[:1])
            lab.publish(root,rows)
            for path in root.glob('ranking-*.json'):
                self.assertEqual(lab.read(path)[0]['key'],'control')
