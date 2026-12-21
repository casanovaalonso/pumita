"""Offline Qwen4 MoE study. Compare exact sums of eight routed outputs, holding routes fixed."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from qwen4_reference import ROOT, TRACE, LAYERS, read, routes
from qwen3_trellis import levels, init_device
from qwen3_ldlq import factor, encode_rows, unpack
from amd_q2 import rotate

# A: 16 windows for null directions, B: 16 for code selection,
# 32 for fitting gains, final 24 windows for evaluation only.
NULL, SELECT, TRAIN, TOTAL = 4096,8192,16384,22528
E,K,H,D = 256,8,512,2048


def unrotate(x):
    r,n = x.shape
    for k in (1,2,4,8,16,32):
        a,b = x.reshape(-1,2,k).unbind(1)
        x = torch.stack((a+b,a-b),1)
    j = torch.arange(1,n+1,device=x.device,dtype=torch.long)
    s = 1.-2.*((((j*2654435761)^(j*j*2246822519))>>31)&1).float()
    return x.view(r,-1,64).transpose(1,2).reshape(r,n)*s*.125


def decode(raw,table,cols):
    return unpack(raw.reshape(-1,18),table).view(-1,cols)


def scale_codes(data,gain):
    d = data.reshape(len(gain),-1,18).copy()
    s = d[:,:,:2].copy().view('<f2').astype('f4')
    d[:,:,:2] = (s*gain[:,None,None]).astype('<f2').view('u1')
    return d.reshape(data.shape)


def project_null(error,cal):
    # Economy QR in double. Never build an input-width square projector.
    if not len(cal) or len(cal)>=cal.shape[1]:
        return torch.zeros_like(error)
    basis = np.linalg.qr(cal.cpu().numpy().T.astype('f8'),mode='reduced')[0]
    basis = torch.from_numpy(basis.astype('f4')).to(error.device)
    return error-(error@basis)@basis.T


def dispatch(x,router):
    ids,prob = routes(x,router)
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    by_expert = order.split(torch.bincount(flat,minlength=E).tolist())
    return ids,prob,by_expert


def down_weight(raw,table,extra,scale,mask,gain):
    # 2.25 bpw base, plus a sign and an FP16 scale per selected 64-wide group.
    base = decode(scale_codes(raw,gain),table,H)
    correction = (scale*torch.as_tensor(gain,device=scale.device)[:,None]).half().float()
    return base+(extra.view(D,8,64)*(correction*mask)[:,:,None]).reshape(D,H)


def aggregate(a):
    return a.view(-1,K,D).sum(1)


def metrics(y,ref,offset):
    err = y-ref
    individual = err.view(-1,256*K,D).square().sum((1,2)).double().cpu().numpy()
    summed = aggregate(err).view(-1,256,D).square().sum((1,2)).double().cpu().numpy()
    target = aggregate(ref).view(-1,256,D).square().sum((1,2)).double().cpu().numpy()
    return dict(first_token=offset,independent=float(individual.sum()),mixture=float(summed.sum()),
                cross=float((summed-individual).sum()),relative_l2=float(np.sqrt(summed.sum()/target.sum())),
                per_window=summed.tolist())


def gain_fit(y,ref,ids,joint,ridge=.25):
    """Same constrained per-expert/output-row scale freedom in both arms."""
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    slots = order.split(torch.bincount(flat,minlength=E).tolist())
    def reduce(z):
        return torch.stack([z[s].sum(0) for s in slots])
    diag = reduce(y.square()).clamp_min(1e-18)
    error = y-ref
    gain = (-reduce(y*error)/((1+ridge)*diag)).clamp(-.2,.2)
    if joint:
        # Normalize by the independent diagonal. Spectral upper bound K+ridge
        # follows from Cauchy-Schwarz for K active experts at each token.
        for _ in range(24):
            residual = aggregate(error+gain[flat]*y)
            grad = reduce((residual[:,None,:]*y.view(-1,K,D)).view_as(y))
            gain = (gain-(grad/diag+ridge*gain)*(1.7/(K+ridge))).clamp(-.2,.2)
    return (gain+1).cpu().numpy()


def make_bank(dev,x,gu,down,slots,prob,table):
    xr = rotate(x)
    factors = factor((xr[:TRAIN].T@xr[:TRAIN]/TRAIN).cpu().numpy())
    gates,ups,adjusted = [],[],[]
    gram = torch.zeros(H,H,device=x.device)
    target = torch.empty(len(x)*K,D,device=x.device)
    max_drift = 0.
    changed = 0
    for start in range(0,E,8):
        chunk = gu[start:start+8].float()
        packed = encode_rows(dev,chunk.reshape(-1,D),table,*factors).reshape(len(chunk),2,H,-1)
        perturb = []
        costs = []
        for j,w in enumerate(chunk):
            e = start+j
            s = slots[e]
            idx = s//K
            g,u = F.linear(x[idx],w).chunk(2,-1)
            h = F.silu(g)*u
            target[s] = F.linear(h,down[e].float())*prob.flatten()[s,None]
            hr = rotate(h[idx<TRAIN])
            gram.addmm_(hr.T,hr)
            gate,up = packed[j]
            gates.append(gate)
            ups.append(up)
            init = decode(up,table,D)
            cal = x[idx[idx<NULL]]
            delta = project_null(unrotate(init)-w[H:],cal)
            if len(cal):
                max_drift = max(max_drift,float((cal@delta.T).norm()/(cal@w[H:].T).norm().clamp_min(1e-10)))
            perturb.append(delta)
            keep = (idx>=NULL)&(idx<SELECT)
            z = xr[idx[keep]]
            weight = (F.silu(z@decode(gate,table,D).T)*prob.flatten()[s[keep],None]).square()
            costs.append((z,u[keep],weight))
        selected = packed[:,1].copy()
        best = []
        for alpha in (0,-.5,-.125,.125,.5):
            if alpha:
                moved = chunk[:,H:]+alpha*torch.stack(perturb)
                candidate = encode_rows(dev,moved.reshape(-1,D),table,*factors).reshape(len(chunk),H,-1)
            else:
                candidate = packed[:,1]
            for j,(z,u,weight) in enumerate(costs):
                q = decode(candidate[j],table,D)
                loss = ((z@q.T-u).square()*weight).sum(0)
                if alpha==0:
                    best.append(loss)
                else:
                    take = (loss<best[j]).cpu().numpy()
                    selected[j,take] = candidate[j,take]
                    best[j] = torch.minimum(best[j],loss)
        changed += int((selected!=packed[:,1]).any(2).sum())
        adjusted.extend(selected)
        if start%64==0: print('gate/up',start,flush=True)
    assert max_drift<1e-4
    factors = factor((gram/(TRAIN*K)).cpu().numpy())
    bottom = []
    for chunk in down.split(8):
        packed = encode_rows(dev,chunk.float().reshape(-1,H),table,*factors)
        bottom.extend(packed.reshape(len(chunk),D,-1))
    return target,(gates,ups,adjusted,bottom),dict(max_null_ratio=max_drift,up_rows_changed=changed)


def latent(xr,slots,bank,table,use_null):
    gates,ups,adjusted,_ = bank
    hidden = torch.empty(len(xr)*K,H,device=xr.device)
    for e,s in enumerate(slots):
        z = xr[s//K]
        gate = z@decode(gates[e],table,D).T
        up = z@decode((adjusted if use_null else ups)[e],table,D).T
        hidden[s] = rotate(F.silu(gate)*up)
    return hidden


def residual(down,raw,table):
    error = (rotate(down.float())-decode(raw,table,H)).view(D,8,64)
    sign = torch.where(error<0,-1.,1.)
    scale = error.abs().mean(-1).clamp_min(2**-24).half().float()
    return sign,scale


def allocate(hidden,prob,slots,bank,down,target,table):
    # Marginal reduction on the selection set under the independent loss.
    savings = []
    for e,s in enumerate(slots):
        s = s[(s>=NULL*K)&(s<SELECT*K)]
        h = hidden[s]*prob.flatten()[s,None]
        raw = bank[3][e]
        sign,scale = residual(down[e],raw,table)
        q = decode(raw,table,H)
        before = h@q.T-target[s]
        after = before+h@(sign*scale[:,:,None]).view(D,H).T
        savings.append(float(before.square().sum()-after.square().sum()))
    return np.argsort(-np.array(savings),kind='stable')[:64].tolist()


def render(hidden,prob,slots,bank,down,table,allocation,gains=None):
    out = torch.empty(len(hidden),D,device=hidden.device)
    fixed = torch.tensor([1,0,0,0,1,0,0,0],device=hidden.device)
    if gains is None:
        gains = np.ones((E,D),dtype='f4')
    for e,s in enumerate(slots):
        raw = bank[3][e]
        sign,scale = residual(down[e],raw,table)
        mask = fixed if allocation is None else float(e in allocation)
        weight = down_weight(raw,table,sign,scale,mask,gains[e])
        out[s] = (hidden[s]@weight.T)*prob.flatten()[s,None]
    return out


@torch.no_grad()
def experiment(layer,trace,dev,table):
    x = torch.from_numpy(np.fromfile(TRACE/f'{trace}{layer}.f32','<f4').reshape(TOTAL,D)).to('cuda')
    prefix = f'layers.{layer}.mlp.'
    ids,prob,slots = dispatch(x,read(prefix+'gate.weight').float())
    gu = read(prefix+'experts.gate_up_proj')
    down = read(prefix+'experts.down_proj')
    assert gu.shape==(E,2*H,D) and down.shape==(E,D,H)
    assert gu.dtype==down.dtype==torch.bfloat16
    ref,bank,info = make_bank(dev,x,gu,down,slots,prob,table)
    del gu
    info['route_counts'] = [len(s) for s in slots]
    info['trace'] = trace
    info['bpw'] = 2.25+1.25/12
    fit = slice(SELECT*K,TRAIN*K)
    valid = slice(TRAIN*K,None)
    xr = rotate(x)
    for use_null in (False,True):
        hidden = latent(xr,slots,bank,table,use_null)
        for dynamic in ([False,True] if use_null else [False]):
            plan = allocate(hidden,prob,slots,bank,down,ref,table) if dynamic else None
            if dynamic: info['extra_experts']=plan
            y = render(hidden,prob,slots,bank,down,table,plan)
            independent,joint = ('A','C') if not use_null else ('B','BC') if not dynamic else ('BD','D')
            info[independent+'_raw'] = metrics(y[valid],ref[valid],TRAIN)
            for name in (independent,joint):
                gains = gain_fit(y[fit],ref[fit],ids[SELECT:TRAIN],name==joint)
                fitted = render(hidden,prob,slots,bank,down,table,plan,gains)
                info[name] = dict(train=metrics(fitted[fit],ref[fit],SELECT),
                                  dev=metrics(fitted[valid],ref[valid],TRAIN))
                print(layer,name,info[name]['dev']['relative_l2'],flush=True)
                del fitted
            del y
        del hidden
    return info


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--layers',nargs='+',type=int,default=list(LAYERS))
    parser.add_argument('--trace',default='bf16-')
    args=parser.parse_args()
    torch.set_num_threads(4)
    table=torch.from_numpy(levels()).to('cuda')
    device=init_device()
    try:
        for i in args.layers:
            start=time.monotonic()
            report=experiment(i,args.trace,device,table)
            report['seconds']=time.monotonic()-start
            path=ROOT/f'results/trellis-amd/qwen4-{args.trace}compensation-{i}.json'
            path.write_text(json.dumps(report,indent=2)+'\n')
    finally:
        device.close()
