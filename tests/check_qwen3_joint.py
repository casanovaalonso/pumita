"""Compare the dense fitting objective against an explicit small least-squares system."""
import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from qwen3_joint import fit, whiten, score, GROUPS

torch.manual_seed(7)
q = torch.randn(32,24,dtype=torch.float64)
h = q + torch.randn_like(q)*.15
w = torch.randn(10,24,dtype=torch.float64)
d = w + torch.randn_like(w)*.15
rows,t = whiten(d)
torch.testing.assert_close(rows@rows.T,torch.eye(10,dtype=q.dtype))
for original,down in ((w,d),(t@w,rows)):
    group,joint = fit(h,q,original,down)
    def explicit(h,q,w,d):
        a = (q[:,None,:]*d[None,:,:]).reshape(-1,q.shape[1])
        b = (h@w.T-q@d.T).flatten()
        normal = a.T@a
        normal.diagonal().mul_(1.1)
        return (1+torch.linalg.solve(normal,a.T@b)).clamp(.8,1.2)
    torch.testing.assert_close(joint,explicit(h,q,original,down))
    torch.testing.assert_close(group,torch.cat([explicit(*parts) for parts in
        zip(*(a.chunk(GROUPS,1) for a in (h,q,original,down)))]))
    err=[b@e.T-a@c.T for a,b,c,e in zip(*(v.chunk(GROUPS,1) for v in (h,q,original,down)))]
    cross=sum(float(2*(err[i]*err[j]).sum()) for i in range(GROUPS) for j in range(i))
    assert abs(cross-score(h,q,original,down)['cross'])<1e-8
print('Dense group, joint, whitening and cross terms passed')
