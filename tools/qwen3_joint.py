"""Offline scale calibration on eight always-active slices of a dense SwiGLU FFN."""
import argparse
import json
import shutil
import time
import numpy as np
import torch
from safetensors import safe_open
from qwen3_sum_inputs import OUT, TRAIN, ROOT, MODEL
from qwen3_trellis import gguf, levels
from qwen3_ldlq import unpack, rotate

SOURCE = ROOT/'build/Qwen3-8B-LDLQ98k.gguf'
MODES = ('Group','Joint','GroupVis','JointVis')
GROUPS = 8


def unrotate(x):
    r,n = x.shape
    for k in (1,2,4,8,16,32):
        a,b = x.reshape(-1,2,k).unbind(1)
        x = torch.stack((a+b,a-b),1)
    j = torch.arange(1,n+1,device=x.device,dtype=torch.long)
    s = 1.-2.*((((j*2654435761)^(j*j*2246822519))>>31)&1).float()
    return x.view(r,-1,64).transpose(1,2).reshape(r,n)*s*.125


def decode(raw,table,cols):
    return torch.cat([unpack(v.reshape(-1,18),table).view(-1,cols) for v in np.array_split(raw,8)])


def apply_gain(data,gain):
    d = data.reshape(len(gain),-1,18).copy()
    s = d[:,:,:2].copy().view('<f2').astype('f4')
    d[:,:,:2] = (s*gain[:,None,None]).astype('<f2').view('u1')
    return d.reshape(data.shape)


def solve(a,b,ridge=.1):
    """Diagonally preconditioned CG, one gain per hidden channel."""
    scale = a.diagonal().clamp_min(1e-16).rsqrt()
    a *= scale[:,None]
    a *= scale[None,:]
    a.diagonal().add_(ridge)
    residual = b*scale
    direction = residual.clone()
    out = torch.zeros_like(b)
    rr = residual@residual
    for _ in range(24):
        ad = a@direction
        step = rr/(direction@ad).clamp_min(1e-25)
        out += step*direction
        residual -= step*ad
        updated = residual@residual
        direction = residual+direction*(updated/rr.clamp_min(1e-25))
        rr = updated
    return (1+out*scale).clamp(.8,1.2)


def whiten(down):
    gram = (down@down.T).cpu().numpy().astype('f8')
    inv = np.linalg.inv(np.linalg.cholesky((gram+gram.T)*.5))
    transform = torch.from_numpy(inv).to(device=down.device,dtype=down.dtype)
    rows = transform@down
    check = rows@rows.T
    check.diagonal().sub_(1)
    assert check.norm().item()/len(rows)**.5 < 1e-4
    return rows,transform


def fit(h,q,w,d):
    # For gains a, the objective is ||(q*a) D.T - h W.T||^2.
    # Joint normal matrix = (q.T q) elementwise multiplied by (D.T D).
    a = q.T@q
    a *= d.T@d
    rhs = ((h@w.T-q@d.T)@d*q).sum(0)
    split = []
    step = h.shape[1]//GROUPS
    for j in range(0,h.shape[1],step):
        s = slice(j,j+step)
        pred = q[:,s]
        dg = d[:,s]
        part = ((h[:,s]@w[:,s].T-pred@dg.T)@dg*pred).sum(0)
        split.append(solve(a[s,s].clone(),part))
    return torch.cat(split),solve(a,rhs)


def score(h,q,w,d):
    ref = h@w.T
    total = (q@d.T-ref).square().sum().item()
    individual = sum((b@e.T-a@c.T).square().sum().item()
                     for a,b,c,e in zip(*(v.chunk(GROUPS,1) for v in (h,q,w,d))))
    return dict(relative_l2=(total/ref.square().sum().item())**.5,
                sum_sq=total,individual_sq=individual,cross=total-individual)


@torch.no_grad()
def calibrate(i,raw,index,table):
    x = torch.from_numpy(np.load(OUT/f'{i}.npy')).to('cuda')
    def weight(proj):
        key = f'model.layers.{i}.mlp.{proj}_proj.weight'
        with safe_open(MODEL/index[key],framework='pt',device='cpu') as sf:
            return sf.get_tensor(key).to('cuda').float()
    def data(proj):
        return raw[f'blk.{i}.ffn_{proj}.weight']
    h = torch.nn.functional.silu(x@weight('gate').T)*(x@weight('up').T)
    w = weight('down')
    z = rotate(x)
    gate = torch.nn.functional.silu(z@decode(data('gate'),table,4096).T)
    q = gate*(z@decode(data('up'),table,4096).T)
    d = unrotate(decode(data('down'),table,12288))
    gains = list(fit(h[:TRAIN],q[:TRAIN],w,d))
    visible,t = whiten(d)
    gains.extend(fit(h[:TRAIN],q[:TRAIN],t@w,visible))
    dev = slice(TRAIN,None)
    report = {'base':score(h[dev],q[dev],w,d)}
    for mode,g in zip(MODES,gains):
        assert torch.isfinite(g).all()
        gain = g.cpu().numpy()
        np.save(OUT/f'{mode}-{i}.npy',gain)
        actual = gate[dev]*(z[dev]@decode(apply_gain(data('up'),gain),table,4096).T)
        report[mode] = score(h[dev],actual,w,d)
    return report


def export(mode):
    target = ROOT/f'build/Qwen3-8B-{mode}.gguf'
    temp = target.with_suffix('.gguf.partial')
    if target.exists():
        raise FileExistsError(target)
    shutil.copyfile(SOURCE,temp)
    def write():
        reader = gguf.GGUFReader(temp,mode='r+')
        field = reader.fields['trellis.encoder']
        assert field.contents()=='h64-beam4-ldlq'
        field.parts[field.data[0]][:] = np.frombuffer(('ldlq-'+mode.lower()).ljust(14).encode(),dtype='u1')
        tensors = {v.name:v.data for v in reader.tensors}
        for i in range(36):
            x = tensors[f'blk.{i}.ffn_up.weight']
            new = apply_gain(x,np.load(OUT/f'{mode}-{i}.npy'))
            assert np.array_equal(new.reshape(-1,18)[:,2:],x.reshape(-1,18)[:,2:])
            x[:] = new
        reader.data.flush()
    write()
    temp.rename(target)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--export',action='store_true')
    parser.add_argument('--start',type=int,default=0)
    args = parser.parse_args()
    if args.export:
        for mode in MODES:
            export(mode)
    else:
        reader = gguf.GGUFReader(SOURCE)
        raw = {v.name:v.data for v in reader.tensors}
        index = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
        table = torch.from_numpy(levels()).to('cuda')
        begin = time.monotonic()
        for i in range(args.start,36):
            report = calibrate(i,raw,index,table)
            (OUT/f'loss-{i}.json').write_text(json.dumps(report,indent=2))
            print(i,round(time.monotonic()-begin,1),[round(v['relative_l2'],5) for v in report.values()],flush=True)
