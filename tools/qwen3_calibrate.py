"""Capture input second moments for Qwen3-8B FFNs, in the Trellis2 basis."""
import argparse
import json
import time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from amd_q2 import rotate
from vk_engine import ROOT

MODEL = ROOT/'build/Qwen3-8B'
CACHE = ROOT/'build/qwen3-calibration'


def tokens(multiplier=1):
    import pyarrow.parquet as pq

    tokenizer = Tokenizer.from_file(str(MODEL/'tokenizer.json'))
    docs = []
    for source, field, count in [('general','text',32),('math','text',16),('docs','whole_func_string',16)]:
        count *= multiplier
        file = pq.ParquetFile(ROOT/f'data/english/{source}.parquet')
        ids = []
        for batch in file.iter_batches(batch_size=64,columns=[field]):
            for text in batch.column(0).to_pylist():
                if not text:
                    continue
                seq = tokenizer.encode(text[:6000],add_special_tokens=False).ids
                ids.extend(seq[:256]+[151643])
                if len(ids) >= count*256:
                    break
            if len(ids) >= count*256:
                break
        docs.extend(np.array(ids[:count*256]).reshape(count,256))
    return torch.tensor(np.stack(docs),device='cuda')


def norm(x,w):
    return x * torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6) * w


def capture(x,layer,name,cache,previous,total_positions):
    x = x.reshape(-1,x.shape[-1])
    path = cache/f'{layer}-{name}.npy'
    if path.exists():
        return
    if name not in previous:
        previous[name] = torch.zeros(x.shape[1],x.shape[1],device='cuda')
    gram = previous[name]
    for batch in x.split(2048):
        y = rotate(batch)
        gram.addmm_(y.T,y)
    if not total_positions:
        return
    gram /= total_positions
    if not torch.isfinite(gram).all():
        raise ValueError(f'nonfinite {layer} {name}')
    tmp = path.with_suffix('.tmp.npy')
    np.save(tmp,gram.cpu().numpy())
    tmp.replace(path)


def directory(multiplier):
    return CACHE if multiplier == 1 else CACHE.with_name(f'{CACHE.name}-x{multiplier}')


def extra_sequences(ids,base):
    # Each corpus grows independently. Check the prefix of every domain.
    counts = (32,16,16)
    if len(ids)%64 or len(base)%64 or not 0 < len(base) < len(ids):
        raise ValueError('Expected nested sets of 64 sequences per increment')
    groups = ids.split([n*(len(ids)//64) for n in counts])
    sizes = [n*(len(base)//64) for n in counts]
    original = torch.cat([b[:n] for b,n in zip(groups,sizes)])
    if not np.array_equal(base,original.cpu().numpy()):
        raise ValueError('Base calibration mismatch')
    return torch.cat([b[n:] for b,n in zip(groups,sizes)])


@torch.no_grad()
def main(multiplier, reuse):
    cache = directory(multiplier)
    cache.mkdir(exist_ok=True)
    ids = tokens(multiplier)
    id_file = cache/'ids.npy'
    if id_file.exists() and not np.array_equal(np.load(id_file),ids.cpu().numpy()):
        raise ValueError('Different calibration tokens in cache')
    total = ids.numel()
    if reuse:
        parent = directory(reuse)
        base = np.load(parent/'ids.npy')
        new = extra_sequences(ids,base)
    np.save(id_file,ids.cpu().numpy())
    if reuse:
        ids = new
    def begin(i):
        previous = {}
        if reuse:
            for name in ('up','down'):
                previous[name] = torch.from_numpy(np.load(parent/f'{i}-{name}.npy')).to('cuda')*base.size
        return previous
    def visit(x,i,name,previous,last):
        capture(x,i,name,cache,previous,total if last else 0)
    forward(ids,begin,visit)


@torch.no_grad()
def forward(ids,begin,visit,depth=36):
    """Run original weights, exposing actual inputs before each FFN projection."""
    index = json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    def fetch(key):
        with safe_open(MODEL/index[key],framework='pt',device='cpu') as sf:
            return sf.get_tensor(key).to('cuda').float()
    states = list(fetch('model.embed_tokens.weight')[ids].split(64))
    freq = 1e6**(-torch.arange(0,128,2,device='cuda').float()/128)
    pos = torch.outer(torch.arange(256,device='cuda').float(),freq).repeat(1,2)
    cos,sin = pos.cos(),pos.sin()
    def rope(a):
        u,v = a.chunk(2,-1)
        return a*cos + torch.cat((-v,u),-1)*sin
    start = time.monotonic()
    def layer(i,x,previous,final):
        def w(name):
            return fetch(f'model.layers.{i}.{name}.weight')
        def proj(z,name):
            return F.linear(z,w(name+'_proj'))
        z = norm(x,w('input_layernorm'))
        def head(name):
            return proj(z,'self_attn.'+name).view(len(x),256,-1,128).transpose(1,2)
        q = rope(norm(head('q'),w('self_attn.q_norm')))
        k = rope(norm(head('k'),w('self_attn.k_norm')))
        v = head('v')
        def attention(q,k,v):
            score = q @ k.repeat_interleave(4,1).transpose(-1,-2) / 128**.5
            score.masked_fill_(torch.ones(256,256,dtype=torch.bool,device='cuda').triu(1),-torch.inf)
            return score.softmax(-1) @ v.repeat_interleave(4,1)
        a = torch.cat([attention(*b) for b in zip(q.split(4),k.split(4),v.split(4))])
        x += proj(a.transpose(1,2).reshape_as(x),'self_attn.o')
        z = norm(x,w('post_attention_layernorm'))
        visit(z,i,'up',previous,final)
        hidden = F.silu(proj(z,'mlp.gate')) * proj(z,'mlp.up')
        visit(hidden,i,'down',previous,final)
        x += proj(hidden,'mlp.down')
        del hidden
    for i in range(depth):
        previous = begin(i)
        for j,x in enumerate(states):
            layer(i,x,previous,j==len(states)-1)
        del previous
        print(i,round(time.monotonic()-start,1),x.abs().mean().item(),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--multiplier',type=int,choices=range(1,7),default=1)
    parser.add_argument('--reuse',type=int,choices=range(1,6),help='Reuse a completed smaller capture')
    args = parser.parse_args()
    main(args.multiplier,args.reuse)
