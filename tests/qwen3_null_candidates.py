"""Move real rows through the calibration null space before the same LDLQ encoder."""
import json
import numpy as np
import torch
from safetensors import safe_open
from qwen3_nullspace import LAYERS, OUT, MODEL, ROOT, N, directory, levels, rotate, inverse_rotation, decode, gguf
from qwen3_ldlq import Sweep
from qwen3_trellis import init_device


def eta(x,d):
    return float((x@d.T).square().sum()*x.shape[1]/(x.square().sum()*d.square().sum()))


def ffn_control(i,x,ids,index,tensors,table):
    def weight(proj):
        key = f'model.layers.{i}.mlp.{proj}_proj.weight'
        with safe_open(MODEL/index[key],framework='pt',device='cpu') as sf:
            return sf.get_tensor(key).to('cuda').float()
    def quant(proj):
        return decode(tensors[f'blk.{i}.ffn_{proj}.weight'],12288 if proj=='down' else 4096,table)
    h = torch.nn.functional.silu(x@weight('gate').T)*(x@weight('up').T)
    ref = h@weight('down').T
    z = rotate(x)
    gate = torch.nn.functional.silu(z@quant('gate').T)
    q = inverse_rotation(quant('down'))
    err = (gate*(z@quant('up').T))@q.T-ref
    selector = torch.as_tensor(ids,device=x.device)
    return err,gate[:,selector],q[:,selector]


@torch.no_grad()
def probe(i,dev,sweep,index,tensors):
    rng = np.random.default_rng(42)
    key = f'model.layers.{i}.mlp.up_proj.weight'
    ids = np.sort(rng.choice(12288,256,replace=False))
    with safe_open(MODEL/index[key],framework='pt',device='cpu') as sf:
        w = sf.get_tensor(key).float().numpy()[ids]
    x = np.load(OUT/f'{i}.npy')
    # A and B have disjoint windows, with identical domain proportions.
    a,b = x[:N].reshape(16,256,4096)[::2],x[:N].reshape(16,256,4096)[1::2]
    a = a.reshape(-1,4096).astype('f8')
    basis = np.linalg.qr(a.T,mode='reduced')[0]
    gram = np.load(directory(6)/f'{i}-up.npy').astype('f8')
    eig,vec = np.linalg.eigh((gram+gram.T)*.5)
    low = torch.from_numpy(vec[:,:512].copy()).float().to('cuda')
    report = dict(smallest_over_mean=eig[0]/eig.mean(),axes_below_1pct=int((eig<.01*eig.mean()).sum()),
                  low512_energy=eig[:512].sum()/eig.sum(),rows=ids.tolist())
    sel = rotate(torch.from_numpy(b.reshape(-1,4096)).to('cuda'))
    test = rotate(torch.from_numpy(x[N:]).to('cuda'))
    ref = rotate(torch.from_numpy(w).to('cuda'))
    raw = tensors[f'blk.{i}.ffn_up.weight'][ids]
    initial = decode(raw,4096,sweep.table)
    check = sweep.encode(dev,key,w)
    report['identical_blocks'] = float((check.reshape(-1,18)==raw.reshape(-1,18)).all(1).mean())
    residual = inverse_rotation(initial-ref).cpu().numpy().astype('f8')
    null = residual-(residual@basis)@basis.T
    report['relative_null_residual'] = float(np.linalg.norm(null@a.T)/np.linalg.norm(residual@a.T))
    assert report['relative_null_residual'] < 1e-10
    def gpu(d):
        return torch.from_numpy(d).float().to('cuda')
    d = gpu(null)
    signal = initial-ref
    directions = {'sample_null':d,'low512':inverse_rotation((signal@low)@low.T),
                  'direct':gpu(residual),'random':gpu(rng.standard_normal(w.shape))}
    def losses(q,inputs):
        return ((q-ref)@inputs.T).square().sum(1)
    original = losses(initial,test)
    err,gate,down_columns = ffn_control(i,gpu(x[N:]),ids,index,tensors,sweep.table)
    base = err.reshape(-1,256,4096).square().sum((1,2))
    for name,direction in directions.items():
        direction = direction*(d.norm(dim=1)/direction.norm(dim=1).clamp_min(1e-20))[:,None]
        best = initial.clone()
        score = losses(best,sel)
        start = score.sum().item()
        selected = torch.zeros(len(w),device='cuda')
        stats = dict(eta_a=eta(gpu(a),direction),eta_b=eta(sel,rotate(direction)),
                     eta_dev=eta(test,rotate(direction)))
        for alpha in (-.5,-.125,.125,.5):
            moved = w+alpha*direction.cpu().numpy()
            if name=='sample_null':
                drift = np.linalg.norm((moved-w)@a.T)/np.linalg.norm(w@a.T)
                stats['max_fp32_drift'] = max(stats.get('max_fp32_drift',0.),float(drift))
            packed = sweep.encode(dev,key,moved)
            q = decode(packed,4096,sweep.table)
            new = losses(q,sel)
            take = new<score
            best[take] = q[take]
            selected[take] = alpha
            score = torch.minimum(score,new)
        final = losses(best,test)
        # Only the selected up rows change. With gate and down frozen their
        # contribution to the FFN output can be updated exactly by linearity.
        updated = err+((test@(best-initial).T)*gate)@down_columns.T
        after = updated.reshape(-1,256,4096).square().sum((1,2))
        stats.update(ffn_sq_reduction=1-after.sum().item()/base.sum().item(),
                     ffn_blocks_improved=int((after<base).sum()))
        stats.update(selected=int((selected!=0).sum()),improved=int((final<original).sum()),
                     selection_reduction=1-score.sum().item()/start,
                     dev_reduction=1-final.sum().item()/original.sum().item())
        report[name] = stats
        print(i,name,stats['eta_dev'],stats['selection_reduction'],stats['dev_reduction'],flush=True)
    return report


if __name__ == '__main__':
    reader = gguf.GGUFReader(ROOT/'build/Qwen3-8B-LDLQ98k.gguf')
    tensors = {t.name:t.data for t in reader.tensors}
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    sweep = Sweep(directory(6),levels())
    dev = init_device()
    try:
        results = {}
        for i in LAYERS:
            results[i] = probe(i,dev,sweep,index,tensors)
            (ROOT/'results/trellis-amd/qwen3-null-candidates.json').write_text(json.dumps(results,indent=2)+'\n')
    finally:
        dev.close()
