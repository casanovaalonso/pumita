import sys
import tempfile
import unittest
from pathlib import Path
from dataclasses import asdict

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import amd_q2
import p1
import p7
import p7_lab as lab


def fixture(recipe,device='cpu'):
    rng=torch.Generator().manual_seed(7)
    def rand(*shape):
        return torch.randn(*shape,generator=rng)
    weights=[(rand(128,64).to(device)*.1,rand(64,128).to(device)*.1) for _ in range(2)]
    ids=torch.tensor([[0,1],[1,0],[0,1],[0,1]])
    x=rand(4,64)
    g=torch.tensor([[.2,.8],[.5,.5],[.35,.65],[.9,.1]])
    cal=x,ids,g
    proj=(torch.ones(64),rand(128,64))
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)
        meta=lab.build(folder,cal,weights.__getitem__,recipe,device,'fixture',
                       shapes=((128,64),(64,128)),count=2,proj=proj)
        out=lab.replay(folder,cal,device,meta)
        audit=lab.read(folder/'audit.json')
        if recipe.sweeps:
            ref=torch.zeros_like(out)
            for i,(w1,w2) in enumerate(weights):
                a,b=torch.where(ids==i)
                ref[a]+=(amd_q2.activation(x[a].to(device)@w1.T)@w2.T).cpu()*g[a,b,None]
            report=audit['compensation']
            assert report['block_after']<=report['block_before']
            torch.testing.assert_close(lab.projected_error(ref,out-ref,proj),
                                       report['block_after'],rtol=2e-5,atol=1e-5)
        if recipe==p7.Recipe():
            raw=bytearray()
            for i,(w1,w2) in enumerate(weights):
                a,b=torch.where(ids==i)
                for q,s in p1.expert(w1,w2,x[a].to(device),g[a,b].to(device),p1.Search()):
                    raw.extend(amd_q2.pack(q,s))
            assert raw==(folder/'experts.bin').read_bytes()
        (folder/'tables.bin').write_bytes(b'changed')
        with unittest.TestCase().assertRaises(ValueError):
            lab.replay(folder,cal,device,meta)
        assert torch.isfinite(out).all()
        return audit


class Integrated(unittest.TestCase):
    def test_control(self):
        fixture(p7.Recipe())

    def test_combined(self):
        recipe=p7.Recipe(search=p1.Search(router=True),w2_bits=6,rotations=4,permute=True,
                         random_orders=1,swaps=1,kernel_budget=1,sweeps=1)
        audit=fixture(recipe)
        for expert in audit['experts']:
            self.assertLessEqual(expert['final'],expert['initial'])
            self.assertTrue(expert['cycles'])
        self.assertEqual(audit['compensation']['proposals'],2)

    def test_trellis_paths_and_mixture(self):
        fixture(p7.Recipe(w1_bits=6,w2_bits=8,kernel_budget=2,sweeps=1,beam=8))

    def test_scalar_sweeps(self):
        fixture(p7.Recipe(kernel_budget=2,cycles=2,sweeps=2,reverse=True))

    def test_basis_and_fitted_table(self):
        fixture(p7.Recipe(w2_bits=6,fit_table=True,latent_trials=4,
                          kernel_budget=1,original_w2=True,sweeps=1))

    def test_configuration(self):
        for opts in [dict(ldlq=True),dict(ldlq=1,w1_bits=12),
                     dict(w2_bits=5),dict(swaps=1),dict(rotations=0),dict(margin=-1),
                     dict(beam=4),dict(w1_bits=6,w2_bits=6,search={'pairs':1})]:
            with self.assertRaises(ValueError):
                p7.Recipe.parse(opts)
        self.assertEqual(p7.Recipe.parse(asdict(p7.Recipe())),p7.Recipe())
