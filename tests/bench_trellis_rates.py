"""Compare packed residual rates on real routed expert inputs. CPU only."""
from contextlib import ExitStack
import json
import numpy as np
from check_ldlq_gguf import ROOT, open_bank
from amd_q2 import MODEL, activation, rotate, mx, safe_open
import torch
from p2 import decode as trellis_decode
from trellis_residual import encode, decode

RATES = (2.25, 3.375, 3.5, 4., 4.5)


def evaluate(layer, files, index):
    trace = sorted((ROOT/'build/scale/traces').glob(f'*/{layer}.npz'))[0]
    with np.load(trace) as z:
        ids = z['ids'].reshape(-1, 10)
        values = z['z'].reshape(-1, 768)
    folder = ROOT/f'results/runs/ldlq4096-x4-v1/layer{layer}'
    bank = open_bank(folder)
    table = torch.from_numpy(np.fromfile(folder/'tables.bin', '<f4'))
    rows = []
    order = np.argsort(-np.bincount(ids.ravel(), minlength=512), kind="stable")
    for expert in order[[0, 7, 31, 63, 127, 191, 255, 383]]:
        positions = np.flatnonzero((ids == expert).any(axis=1))
        if not len(positions):
            continue
        x = torch.from_numpy(values[positions])
        w = [mx(files, index, int(expert), m, 'cpu', layer) for m in (1, 2)]
        target = activation(x @ w[0].T) @ w[1].T
        base = [trellis_decode(bank[expert,j].tobytes(), *v.shape, table) for j,v in enumerate(w)]
        residual = [(rotate(v) - b).numpy() for v,b in zip(w,base)]
        err = {}
        for rate in RATES:
            q = []
            for v, b in zip(residual, base):
                packed = encode(v, rate)
                assert 0 <= rate - (2.25 + 8*len(packed)/v.size) < 80/v.size
                q.append(b + torch.from_numpy(decode(packed, v.shape, rate)))
            actual = rotate(activation(rotate(x) @ q[0].T)) @ q[1].T
            err[rate] = (actual - target).double().square().sum().item()
        rows.append(dict(expert=int(expert), positions=len(x), norm2=target.double().square().sum().item(), error2=err))
    return dict(trace=trace.parent.name, rows=rows)


if __name__ == '__main__':
    torch.set_num_threads(3)
    index = json.loads((MODEL/'consolidated.safetensors.index.json').read_bytes())['weight_map']
    results = {}
    with ExitStack() as stack:
        files = {f:stack.enter_context(safe_open(MODEL/f,framework='pt',device='cpu')) for f in set(index.values())}
        for layer in (7,5,9,12):
            results[layer] = evaluate(layer,files,index)
            rows = results[layer]['rows']
            rel = {r:(sum(x['error2'][r] for x in rows)/sum(x['norm2'] for x in rows))**.5 for r in RATES}
            results[layer]['relative_l2'] = rel
            print(layer, sum(x['positions'] for x in rows), rel, flush=True)
    (ROOT/'results/trellis-amd/rates.json').write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
