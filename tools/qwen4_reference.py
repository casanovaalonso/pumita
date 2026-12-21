"""Layerwise Qwen4 BF16 reference for short text windows, PyTorch ROCm.
Equations checked against HF Transformers modeling_qwen4_moe.py and llama.cpp
qwen4exp.cpp. Text only, no cached state or padding, 256 tokens per sequence.
"""
from pathlib import Path
import json
import time
import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT/'build/Qwen4-35B-A3B'
TRACE = ROOT/'build/q4-trace'
from functools import lru_cache

@lru_cache(maxsize=1)
def weight_index():
    return json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
PREFIX = 'model.language_model.'
LAYERS = (3,18,33)


def read(name,device='cuda',ids=None):
    key = PREFIX+name
    with safe_open(MODEL/weight_index()[key],framework='pt',device='cpu') as sf:
        t = sf.get_tensor(key)
        if ids is not None:
            t = t[ids]
        return t.to(device)


def weights(i,group):
    prefix = f'layers.{i}.{group}.'
    return {k[len(PREFIX+prefix):].removesuffix('.weight'):read(k[len(PREFIX):]).float()
            for k in weight_index() if k.startswith(PREFIX+prefix) and '.experts.' not in k and '.ple_embedding.' not in k}


def mix(x,w):
    y = norm(x,w['hc_norm'].reshape(4,2048)).flatten(-2)
    lo = F.silu(F.linear(y,w['input_mix_weight_down'])*.25)
    gates = F.linear(lo,w['input_mix_weight_up']).sigmoid()
    injection = 2*torch.sigmoid(F.linear(y,w['block_inject_weight'])*.25)
    return (gates*y).unflatten(-1,(4,2048)).mean(-2),injection.unsqueeze(-1)


def norm(x,gamma):
    return x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-6)*(1+gamma)


def causal(x,w,dilation=1):
    w = w.reshape(x.size(-1),-1)
    y = x*w[:,-1]
    for j in range(1,w.size(1)):
        lag = dilation*j
        y[:,lag:] += x[:,:-lag]*w[:,-1-j]
    return F.silu(y)


def ngrams(ids):
    prefix='layers.1.ple.ple_embedding.'
    mul,size,offset = [read(prefix+k,'cpu').flatten() for k in
                       ('layer_multipliers','ngram_heads_vocab_sizes','ngram_heads_offsets')]
    eos = 248044
    assert not (ids==eos).any()
    values = ids*mul[0]
    all_ids = []
    for shift in (1,2):
        values ^= F.pad(ids[:,:-shift],(shift,0),value=eos)*mul[shift]
        sl = slice((shift-1)*8,shift*8)
        all_ids.append(values[:,:,None]%size[sl]+offset[sl])
    gather = torch.cat(all_ids,-1).flatten()
    order = gather.argsort()
    result = torch.empty((len(order),128),dtype=torch.bfloat16)
    total = 0
    j = 0
    while total<=int(gather.max()):
        t = read(prefix+f'ngram_embedding.shard_{j}.weight','cpu')
        assert t.ndim==2 and t.size(1)==128
        where = order[(gather[order]>=total)&(gather[order]<total+len(t))]
        result[where] = t[gather[where]-total]
        total += len(t)
        j += 1
    return result.view(*ids.shape,2048).to('cuda').float()


def ple(x,emb,w):
    k = norm(F.linear(emb,w['key_proj']).view_as(x),w['norm_key'].view(4,2048))
    q = norm(x,w['norm_query'].view(4,2048))
    score = (q*k).sum(-1,keepdim=True)/2048**.5
    v = F.linear(emb,w['value_proj']).unsqueeze(-2)
    z = torch.sigmoid(score.sign()*score.abs().clamp_min(1e-6).sqrt())*v
    y = norm(z,w['norm_conv'].view(4,2048)).flatten(-2)
    return z+causal(y,w['conv1d'],3).view_as(z)


def recurrent(x,w):
    b,t,_ = x.shape
    q,k,v = causal(F.linear(x,w['in_proj_qkv']),w['conv1d']).split((2048,2048,4096),-1)
    def heads(a):
        y = a.reshape(b,t,16,128)
        return (y*torch.rsqrt(y.square().sum(-1,keepdim=True)+1e-6)).repeat_interleave(2,dim=2)
    q,k = heads(q)/128**.5,heads(k)
    v = v.reshape(b,t,32,128)
    decay = (-w['A_log'].exp()*F.softplus(F.linear(x,w['in_proj_a'])+w['dt_bias'])).exp()
    beta = F.linear(x,w['in_proj_b']).sigmoid()
    state = torch.zeros(b,32,128,128,device=x.device)
    out = torch.empty_like(v)
    for j in range(t):
        state *= decay[:,j,:,None,None]
        key = k[:,j,:,None,:]
        delta = (v[:,j]-(key@state).squeeze(-2))*beta[:,j,:,None]
        state += key.transpose(-2,-1)*delta.unsqueeze(-2)
        out[:,j] = (q[:,j,:,None,:]@state).squeeze(-2)
    out *= torch.rsqrt(out.square().mean(-1,keepdim=True)+1e-6)*w['norm']
    return F.linear(out.flatten(-2)*torch.sigmoid(F.linear(x,w['in_proj_z'])),w['out_proj'])


def attention(x,w):
    # The 2048-token indexer budget covers all causal keys in our 256-token windows.
    n = x.size(1)
    assert n<=256
    pos = torch.outer(torch.arange(n,device=x.device).float(),
                      1e7**(-torch.arange(0,64,2,device=x.device).float()/64))
    def rope(a,gamma):
        a = norm(a.transpose(1,2),gamma)
        u,v = a[...,:64].chunk(2,-1)
        return torch.cat([u*pos.cos()-v*pos.sin(),v*pos.cos()+u*pos.sin(),a[...,64:]],-1)
    q,g = F.linear(x,w['q_proj']).unflatten(-1,(16,512)).chunk(2,-1)
    k = F.linear(x,w['k_proj']).unflatten(-1,(2,256))
    v = F.linear(x,w['v_proj']).unflatten(-1,(2,256)).transpose(1,2)
    q,k = rope(q,w['q_norm']),rope(k,w['k_norm'])
    scores = q @ k.repeat_interleave(8,1).transpose(-1,-2)/16
    scores.masked_fill_(torch.ones(n,n,dtype=torch.bool,device=x.device).triu(1),-torch.inf)
    a = (scores.softmax(-1)@v.repeat_interleave(8,1)).transpose(1,2)
    return F.linear((a*g.sigmoid()).flatten(-2),w['o_proj'])


def routes(x,w):
    logits = F.linear(x,w)
    top,idx = logits.topk(8)
    return idx,top.softmax(-1)


def ff(x,w,gu,down):
    z = x.reshape(-1,2048)
    experts,prob = routes(z,w['gate'])
    order = experts.flatten().argsort()
    counts = torch.bincount(experts.flatten(),minlength=256).tolist()
    result = torch.zeros_like(z)
    for j,slots in enumerate(order.split(counts)):
        if len(slots)==0:
            continue
        indices = slots//8
        gate,up = F.linear(z[indices],gu[j].float()).chunk(2,-1)
        value = F.linear(F.silu(gate)*up,down[j].float())
        result[indices] += value*prob.flatten()[slots,None]
    shared = F.silu(F.linear(z,w['shared_expert.gate_proj']))*F.linear(z,w['shared_expert.up_proj'])
    result += F.linear(shared,w['shared_expert.down_proj'])*F.linear(z,w['shared_expert_gate']).sigmoid()
    return result.view_as(x)


@torch.no_grad()
def main():
    torch.set_num_threads(5)
    tok = Tokenizer.from_file(str(MODEL/'tokenizer-compat/tokenizer.json'))
    ids = torch.tensor([tok.encode((TRACE/f'{i}.txt').read_text(encoding='utf8'),add_special_tokens=False).ids[:256]
                        for i in range(88)])
    np.save(TRACE/'tokens.npy',ids.numpy())
    x = read('embed_tokens.weight',ids=ids).float().unsqueeze(2).repeat(1,1,4,1)
    start = time.monotonic()
    for i in range(max(LAYERS)+1):
        if i==1:
            emb = ngrams(ids)
            p = weights(i,'ple')
            for j in range(0,len(ids),8):
                x[j:j+8] += ple(x[j:j+8],emb[j:j+8],p)
            del emb,p
        wa,wm = (weights(i,k+'_hyper_connection') for k in ('attn','mlp'))
        full = i%4==3
        att = weights(i,'self_attn' if full else 'linear_attn')
        z = []
        inject = []
        for batch in x.split(8):
            a,g = mix(batch,wa)
            batch += (attention(a,att) if full else recurrent(a,att)).unsqueeze(2)*g
            a,g = mix(batch,wm)
            z.append(a)
            inject.append(g)
        z = torch.cat(z)
        if not torch.isfinite(z).all(): raise ValueError(f'nonfinite layer {i}')
        print(i,round(time.monotonic()-start,1),z.std().item(),flush=True)
        if i in LAYERS:
            z.cpu().numpy().tofile(TRACE/f'bf16-{i}.f32')
        if i==max(LAYERS): break
        y = ff(z,weights(i,'mlp'),read(f'layers.{i}.mlp.experts.gate_up_proj'),read(f'layers.{i}.mlp.experts.down_proj'))
        x += y.unsqueeze(2)*torch.cat(inject)


if __name__=='__main__':
    main()
