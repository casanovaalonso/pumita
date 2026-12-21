"""Diagnostic of hidden errors in ker(down_proj) with fixed BF16 and decoded T2 weights."""
import argparse
import json
import numpy as np
import torch
from tokenizers import Tokenizer
from check_ldlq_gguf import ROOT, gguf
from qwen3_calibrate import MODEL, directory, forward
from qwen3_trellis import levels
from qwen3_ldlq import unpack
from amd_q2 import rotate

OUT = ROOT/'build/qwen3-null'
LAYERS = (3,18,33)
N = 4096


def capture():
    OUT.mkdir(exist_ok=True)
    ids = np.load(directory(6)/'ids.npy')
    rng = np.random.default_rng(42)
    train = np.concatenate([g[rng.choice(len(g),n,replace=False)] for g,n in
                            zip(np.split(ids,[192,288]),(8,4,4))])
    tok = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    text = (ROOT/'build/qwen3-eval/heldout.txt').read_text(encoding='utf8')
    dev = np.array(tok.encode(text,add_special_tokens=False).ids[:N]).reshape(-1,256)
    batch = np.concatenate([train,dev])
    np.save(OUT/'ids.npy',batch)
    def visit(x,i,name,_,last):
        if i in LAYERS and name == 'up':
            assert last and len(x)==32
            np.save(OUT/f'{i}.npy',x.reshape(-1,4096).cpu().numpy())
    forward(torch.from_numpy(batch).to('cuda'),lambda _:None,visit,max(LAYERS)+1)



def inverse_rotation(x):
    # Transpose of H64 including the interleaving permutation and sign mask.
    rows,n = x.shape
    y = x
    for k in (1,2,4,8,16,32):
        a,b = y.reshape(-1,2,k).unbind(1)
        y = torch.stack((a+b,a-b),1)
    j = torch.arange(1,n+1,device=x.device,dtype=torch.long)
    sign = 1.-2.*((((j*2654435761)^(j*j*2246822519))>>31)&1).float()
    return y.view(rows,-1,64).transpose(1,2).reshape(rows,n)*sign*.125


def basis(w):
    # Whiten the row space without explicitly constructing a 12288-square projector.
    gram = (w @ w.T).cpu().numpy().astype('f8')
    chol = np.linalg.cholesky((gram+gram.T)*.5)
    inv = torch.from_numpy(np.linalg.inv(chol).astype('f4')).to(w.device)
    r = inv@w
    test = r@r.T
    test.diagonal().sub_(1)
    orth = test.norm().item()/len(w)**.5
    assert orth < 1e-4, orth
    return r,orth


def energy(x):
    return x.square().sum().item()


def decode(data,cols,table):
    return torch.cat([unpack(chunk.reshape(-1,18),table).view(-1,cols)
                      for chunk in np.array_split(data,8)])


def propose(hq,h,down,rows,ref,mode):
    # Optimize one gain per up row, with the original Trellis symbols frozen.
    # A single preconditioned step, with a line search along its direction.
    delta = hq-h
    if mode=='hidden':
        residual,grad,diag = delta,delta,1.
    else:
        matrix = rows if mode=='visible' else down
        residual = hq@matrix.T-ref if mode=='joint' else delta@matrix.T
        grad = residual@matrix
        diag = matrix.square().sum(0)
    direction = -(grad*hq).sum(0)/(hq.square().sum(0)*diag).clamp_min(1e-16)
    change = hq*direction
    if mode!='hidden':
        change = change@matrix.T
    step = -(residual*change).sum()/change.square().sum().clamp_min(1e-16)
    return (1.+step*direction).clamp(.8,1.2)


def apply_gain(data,gain):
    packed = data.copy().reshape(len(data),-1,18)
    d = packed[:,:,:2].copy().view('<f2').astype('f4')
    d *= gain.cpu().numpy()[:,None,None]
    packed[:,:,:2] = d.astype('<f2').view('u1')
    return packed.reshape(data.shape)


def score(delta,rows,down,err,ref):
    visible = energy(delta @ rows.T)
    e = energy(delta)
    return dict(hidden_sq=e,null_fraction=1-visible/e,visible_sq=visible,
                up_through_down_sq=energy(delta@down.T),
                output_relative_l2=(energy(err)/energy(ref))**.5,
                output_sq_blocks=err.reshape(-1,256,4096).square().sum((1,2)).tolist())


@torch.no_grad()
def measure(i,data,index,table):
    from safetensors import safe_open
    def weight(name):
        key = f'model.layers.{i}.mlp.{name}_proj.weight'
        with safe_open(MODEL/index[key],framework='pt',device='cpu') as sf:
            return sf.get_tensor(key).to('cuda').float()
    def packed(name):
        return data[f'blk.{i}.ffn_{name}.weight']
    x = torch.from_numpy(np.load(OUT/f'{i}.npy')).to('cuda')
    xr = rotate(x)
    torch.testing.assert_close(inverse_rotation(xr),x,rtol=1e-4,atol=2e-5)
    h = torch.nn.functional.silu(x@weight('gate').T)*(x@weight('up').T)
    gate = torch.nn.functional.silu(xr@decode(packed('gate'),4096,table).T)
    hq = gate*(xr@decode(packed('up'),4096,table).T)
    w = weight('down')
    ref = h@w.T
    qrot = decode(packed('down'),12288,table)
    q = inverse_rotation(qrot)
    torch.testing.assert_close(rotate(hq[:8])@qrot.T,hq[:8]@q.T,rtol=1e-3,atol=2e-4)
    del qrot
    original,o1 = basis(w)
    rows,o2 = basis(q)
    d = hq[N:]-h[N:]
    n = d-(d@original.T)@original
    annihilation = (energy(n@w.T)/energy(d@w.T))**.5
    assert annihilation < 1e-4
    leak = n@q.T
    error = hq@q.T-ref
    dev = error[N:]
    report = dict(orthogonality=[o1,o2],original_null_fraction=energy(n)/energy(d),
                  null_residual=annihilation,leak_sq_ratio=energy(leak)/energy(dev),
                  remove_leak_reduction=1-energy(dev-leak)/energy(dev))
    rng = np.random.default_rng(42)
    # Shuffle hidden units globally, then within strata by activity and column norm.
    activity = (h[:N].square().mean(0)).cpu().numpy()
    norms = q.square().sum(0).cpu().numpy()
    strata = (activity.argsort().argsort()//768)*16+norms.argsort().argsort()//768
    for name in ('global','matched'):
        values = []
        for _ in range(5):
            perm = np.arange(len(activity))
            if name=='global':
                rng.shuffle(perm)
            else:
                for group in np.unique(strata):
                    idx = np.flatnonzero(strata==group)
                    perm[idx] = rng.permutation(idx)
            values.append(1-energy(d[:,torch.from_numpy(perm).to('cuda')]@rows.T)/energy(d))
        report[name] = values
    for mode in ('base','hidden','visible','through','joint'):
        y = hq
        if mode!='base':
            gain = propose(hq[:N],h[:N],q,rows,ref[:N],mode)
            adjusted = apply_gain(packed('up'),gain)
            y = gate*(xr@decode(adjusted,4096,table).T)
        err = y@q.T-ref
        report[mode] = {label:score(y[s]-h[s],rows,q,err[s],ref[s])
                        for label,s in [('train',slice(0,N)),('dev',slice(N,None))]}
        m = report[mode]['dev']
        print(i,mode,m['null_fraction'],m['output_relative_l2'],flush=True)
    return report


def run():
    model = ROOT/'build/Qwen3-8B-LDLQ98k.gguf'
    reader = gguf.GGUFReader(model)
    data = {t.name:t.data for t in reader.tensors}
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    table = torch.from_numpy(levels()).to('cuda')
    report = {}
    for i in LAYERS:
        report[i] = measure(i,data,index,table)
        (ROOT/'results/trellis-amd/qwen3-nullspace.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',action='store_true')
    if parser.parse_args().capture:
        capture()
    else:
        run()

