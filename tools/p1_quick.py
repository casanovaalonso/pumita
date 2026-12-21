"""Paired layer-5 screen. CPU by default. Only --full reports full block error."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import json
import time
from amd_q2 import torch, safe_open, MODEL, ROOT, REV, mx, pack, decode, SIZE, rotate, activation, objective
import numpy as np
from capture28 import sha
from eval28 import digest,save,validate
from p1 import Search,expert
from p1_router import expert_samples,effective_size


VARIANTS=[Search(i) for i in (0,4,5,8,16,32)]+[Search(scales=1),Search(pairs=1),Search(router=True)]


def read(path):
    return json.loads(path.read_bytes())


def calibration(base,n):
    folder=base/'build/scale'/f'x{n}'
    docs=read(folder/'cal.json')
    meta=read(folder/'capture.json')
    if (digest(docs)!=meta['corpus'] or sha(folder/'sources.json')!=meta['sources']
            or len(docs)!=9*n or len(meta['batches'])*18!=len(docs)):
        raise ValueError('Corpus mismatch')
    rows=[]
    for j,key in enumerate(meta['batches']):
        identity=dict(corpus=digest(docs[j*18:j*18+18]),engine=digest(meta['provenance']))
        path=folder.parent/'traces'/digest(identity)
        stamp=read(path/'capture.json')
        if (stamp['identity']!=identity or sha(path/'capture.json')!=key or
                sha(path/'5.npz')!=stamp['layers']['5']):
            raise ValueError('Stale trace')
        with np.load(path/'5.npz',allow_pickle=False) as data:
            rows.append([torch.from_numpy(data[k]).flatten(0,1) for k in ('z','ids','g')])
    return docs,[torch.cat(parts) for parts in zip(*rows)]


def validation(base,cal):
    source=base/'build/domain'
    if sha(source/'corpus.json')!=read(ROOT/'results/domain/b1.json')['corpus_sha256']:
        raise ValueError('B1 mismatch')
    docs=[dict(d,source=d['repo']) for d in read(source/'corpus.json') if d['split']=='val']
    validate(docs,cal)
    rows=[]
    for d in docs:
        row=torch.load(source/(d['id']+'.pt'),map_location='cpu',weights_only=True)
        if (row['revision']!=REV or row['tokens']!=[1]+d['tokens'] or row['layer']!=5 or
                any(row[k]!=d[k] for k in ('id','split','repo','domain'))):
            raise ValueError('Invalid validation trace')
        rows.append(row)
    samples=[torch.cat([r[k] for r in rows]) for k in ('z','ids','g','shared')]
    if len(docs)!=6 or len(samples[0])!=2304:
        raise ValueError('Validation coverage')
    return docs,samples


def select(ids,full):
    if full:
        return range(512)
    counts=torch.bincount(ids.long().flatten(),minlength=512)
    order=sorted(range(512),key=lambda i:(int(counts[i]),i))
    return [order[i] for i in (0,255,-1)]


def energy(x):
    return x.double().square().sum().item()


def sync(device):
    if device=='cuda':
        torch.cuda.synchronize()


@torch.inference_mode()
def run(base,factor,device,full,variants):
    cal,(z,ids,g)=calibration(base,factor)
    docs,(val,iv,gv,shared)=validation(base,cal)
    selected=select(ids,full)
    index=read(MODEL/'consolidated.safetensors.index.json')['weight_map']
    hashes=read(ROOT/'results/domain/model_sha256.json')
    if set(hashes)!=set(index.values()):
        raise ValueError('Shard list')
    for shard in hashes:
        if (MODEL/'.cache/huggingface/download'/(shard+'.metadata')).read_text().splitlines()[0]!=REV:
            raise ValueError(shard)
        if full and sha(MODEL/shard)!=hashes[shard]:
            raise ValueError(shard)
    ref=torch.zeros_like(val)
    mixes={v:torch.zeros_like(val) for v in variants}
    stats={v:dict(seconds=0.,calibration=0.,weighted_calibration=0.,expert_error=0.) for v in variants}
    rows=[]
    reference=0.
    different=[]
    with ExitStack() as stack:
        control=None
        if full and device=='cuda':
            folder=base/'build/scale'/f'x{factor}'
            info=read(folder/'manifest.json')
            entry=info['banks'][0]
            binary=folder/'layer5.bin'
            if (info['capture']!=sha(folder/'capture.json') or entry['layer']!=5 or info['steps']!=4
                    or binary.stat().st_size!=512*SIZE or sha(binary)!=entry['sha256']):
                raise ValueError('Frozen bank mismatch')
            control=stack.enter_context(binary.open('rb'))
        files={p:stack.enter_context(safe_open(MODEL/p,framework='pt',device='cpu')) for p in hashes}
        for pos,i in enumerate(selected):
            x,weights=expert_samples(z,ids,g,i)
            a,b=torch.where(iv==i)
            x,weights=x.to(device),weights.to(device)
            inputs=val[a].to(device)
            w1,w2=[mx(files,index,i,m,device) for m in (1,2)]
            target=(activation(inputs@w1.T)@w2.T).cpu()*gv[a,b,None]
            reference+=energy(target)
            ref[a]+=target
            rows.append(dict(expert=i,cal=len(x),effective=effective_size(weights),val=len(a),
                             reference=energy(target),squared_errors={}))
            h=activation(x@w1.T)
            for v in variants:
                metric=stats[v]
                sync(device)
                start=time.perf_counter()
                pairs=expert(w1,w2,x,weights,v,metric)
                sync(device)
                metric['seconds']+=time.perf_counter()-start
                quantized=[]
                for (q,s),w,u in zip(pairs,(w1,w2),(x,h)):
                    blob=pack(q,s)
                    if control and v==Search() and control.read(SIZE//2)!=blob:
                        different.append([i,len(quantized)+1])
                    if len(blob)!=SIZE//2 or not torch.isfinite(s).all() or not (s>0).all():
                        raise ValueError('Invalid grid')
                    restored=decode(blob,*w.shape)
                    torch.testing.assert_close(restored,q.cpu(),rtol=0,atol=0)
                    quantized.append(restored.to(device))
                    e=rotate(w)-q
                    t=rotate(u)
                    metric['calibration']+=objective(e,t)
                    metric['weighted_calibration']+=objective(e,t*weights[:,None])
                q1,q2=quantized
                pred=(rotate(activation(rotate(inputs)@q1.T))@q2.T).cpu()*gv[a,b,None]
                mixes[v][a]+=pred
                err=energy(pred-target)
                rows[-1]['squared_errors'][v.label]=err
                metric['expert_error']+=err
            if pos%16==0:
                print(pos,i,rows[-1],flush=True)
        if full:
            def weight(name):
                k='layers.5.'+name+'.weight'
                return files[index[k]].get_tensor(k).float().to(device)
            norm,up=weight('routed_expert_norm'),weight('routed_expert_up_proj')
            branch=activation(shared.to(device)@weight('shared_experts.w1').T)@weight('shared_experts.w2').T
            def block(m):
                v=m.to(device)
                return ((v*torch.rsqrt(v.square().mean(1,True)+1e-5)*norm)@up.T+branch).cpu()
            original=block(ref)
            for v in variants:
                out=block(mixes[v])
                for domain in ('code','general'):
                    mask=torch.tensor([d['domain']==domain for d in docs]).repeat_interleave(384)
                    for key,r,c in [('mixture',ref,mixes[v]),('block',original,out)]:
                        stats[v][domain+'_'+key]=energy(c[mask]-r[mask])/energy(r[mask])
    for m in stats.values():
        m['expert_error']/=reference
        m['gain_per_second']=(stats[Search(0)]['calibration']-m['calibration'])/m['seconds']
    return dict(factor=factor,device=device,full=full,calibration=digest(cal),validation=digest(docs),
                experts=rows,metrics={v.label:stats[v] for v in variants},
                control_differences=different if control else None,
                sources={p.name:sha(p) for p in [*ROOT.glob('tools/p1*.py'),ROOT/'tools/amd_q2.py']})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--workspace',type=Path,default=ROOT)
    p.add_argument('--factor',type=int,choices=(4,16,64),default=4)
    p.add_argument('--full',action='store_true')
    p.add_argument('--gpu',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():
        p.error('Choose an unused output path')
    torch.set_num_threads(2)
    result=run(args.workspace.resolve(),args.factor,'cuda' if args.gpu else 'cpu',args.full,VARIANTS)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    save(args.output,result)
    if result['control_differences']:
        raise ValueError('Control bytes differ. Inspect output before interpreting differences.')
    print(result['metrics'])
