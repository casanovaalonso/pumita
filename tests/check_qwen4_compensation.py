"""Synthetic cancellation and packing tests. No downloaded weights needed beyond the index."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
import numpy as np
import torch
import qwen4_compensation as q

torch.manual_seed(42)
q.E=8
q.NULL,q.SELECT,q.TRAIN,q.TOTAL=256,512,768,1024
x=torch.randn(1024,2048,device='cuda')
w=torch.randn(8,2048,device='cuda')*.02
gu=(torch.randn(8,1024,2048,device='cuda')*.02).bfloat16()
down=(torch.randn(8,2048,512,device='cuda')*.02).bfloat16()
ids,p,slots=q.dispatch(x,w)
torch.testing.assert_close(q.unrotate(q.rotate(x)),x)
dev=q.init_device()
table=torch.from_numpy(q.levels()).to('cuda')
try:
    target,bank,info=q.make_bank(dev,x,gu,down,slots,p,table)
    h=q.latent(q.rotate(x),slots,bank,table,False)
    y=q.render(h,p,slots,bank,down,table,None)
    a=q.gain_fit(y,target,ids,False)
    c=q.gain_fit(y,target,ids,True)
    yy=[q.render(h,p,slots,bank,down,table,None,g) for g in (a,c)]
    scores=[q.metrics(v,target,0) for v in yy]
    print(info,[s['mixture'] for s in scores])
    assert scores[1]['mixture']<scores[0]['mixture']
    for z in yy:
        residual=(z-target).reshape(-1,8,2048).double()
        cross=sum(2*(residual[:,i]*residual[:,j]).sum().item() for i in range(8) for j in range(i))
        np.testing.assert_allclose(q.metrics(z,target,0)['cross'],cross,rtol=1e-4,atol=.005)
finally:
    dev.close()
