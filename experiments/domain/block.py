"""Fixed-route B4 with all ten experts and all shared weights kept in the comparison."""
import hashlib, json, time, sys
import torch
from .trace import Model,load,OUT,save,arch,codecs,DEVICE,BUILD,P
from .moments import pilots
from .search import parts,pack,METHODS,metrics


def interactions(terms):
    diagonal=sum(float(t.double().square().sum()) for t in terms)
    total=float(sum(t.double() for t in terms).square().sum())
    return diagonal,total-diagonal,total


def record(i,method,budget,stage,tag=0):
    fields=[]
    for m in (1,2):
        method_m=method if str(m) in stage else 'R'
        file=BUILD/'weights'/str(i)/f'w{m}_{budget}_{tag}'/(method_m+'.bin')
        blob=file.read_bytes()
        manifest=json.loads((OUT/f'b4_{i}_w{m}_{budget}_{tag}.json').read_bytes())['variants'][method_m]
        if len(blob)!=1582592 or hashlib.sha256(blob).hexdigest()!=manifest['sha256']: raise ValueError(file)
        fields.extend(parts(blob)[2*m-2:2*m])
    return pack(*fields)


def rtr(blob,z,table):
    ws=parts(blob)
    v=z
    for m in (0,1):
        packed=ws[2*m].to(DEVICE)
        cols=v.shape[-1]
        # Six consecutive two-bit symbols, zero-extend the last word.
        pad=torch.nn.functional.pad(packed,(0,1)).long() & 0xffffffff
        shifts=torch.arange(16,device=DEVICE)*2
        pair=(pad[:,:-1]|(pad[:,1:]<<32))[:,:,None]
        indices=((pair>>shifts)&4095).reshape(len(packed),cols).flip(1)
        w=table[indices]
        v=(codecs.rotate(v)@w.T)*ws[2*m+1].to(DEVICE).float()
        if m==0: v=arch.clamped_relu2(v,routed=True)
    return v


def evaluate(model,rows,tag=0):
    cat=lambda k: torch.cat([d[k] for d in rows])
    z=cat('z').to(DEVICE)
    ids,g=cat('ids'),cat('g').to(DEVICE)
    table=model.table.to(DEVICE)
    selected=pilots()
    base=torch.zeros_like(z)
    original=torch.zeros_like(z)
    fixed={}
    for i in ids.unique().tolist():
        a,b=torch.where(ids==i)
        x=z[a]
        coef=g[a,b,None]
        y=arch.clamped_relu2(x@model.mx(i,1).T,routed=True)@model.mx(i,2).T
        pub=rtr(model.record(i),x,table)
        if i in selected:
            fixed[i]=(a,x,coef,y,pub)
        original[a]+=coef*y
        base[a]+=coef*pub
    print('active experts',len(ids.unique()),flush=True)
    weight=lambda k:model[P+k+'.weight'].to(DEVICE).float()
    up,norm=weight('routed_expert_up_proj'),weight('routed_expert_norm')
    shared=arch.clamped_relu2(cat('shared').to(DEVICE)@weight('shared_experts.w1').T)@weight('shared_experts.w2').T
    def stages(v):
        normalized=arch.rms_norm(v,norm,1e-5)
        projection=normalized@up.T
        return dict(mixture=v,norm=normalized,projection=projection,block=projection+shared)
    target=stages(original)
    result={}
    for budget in ((16,) if tag else (1,4,16)):
        for stage in ('2','1','12'):
            for method in METHODS:
                if method=='R' and 'R' in result: continue
                terms=[]
                offset=base.clone()
                for i,(a,x,coef,y,pub) in fixed.items():
                    alt=pub if method=='R' else rtr(record(i,method,budget,stage,tag),x,table)
                    changes=torch.zeros_like(z)
                    changes[a]=coef*(alt-y)
                    terms.append(changes)
                    offset[a]-=coef*(pub-y)
                terms.append(offset-original)
                approx=stages(original+sum(terms))
                out=[]
                for j,d in enumerate(rows):
                    s=slice(384*j,384*(j+1))
                    diagonal,cross,total=interactions([t[s] for t in terms])
                    data={k:metrics(v[s],target[k][s]) for k,v in approx.items()}
                    out.append(dict(id=d['id'],repo=d['repo'],domain=d['domain'],lang=d['lang'],
                                    diagonal=diagonal,cross=cross,total=total,**data))
                result[f'{method}-{stage}-{budget}' if method!='R' else 'R']=out
    return result


def pooled(rows,domain,stage='block'):
    selected=[r[stage] for r in rows if r['domain']==domain]
    return sum(s['mse'] for s in selected)/sum(s['mse']/s['relative'] for s in selected)


@torch.inference_mode()
def main(split):
    if split not in ('val','test'): raise ValueError(split)
    lock=OUT/'selection.json'
    if split=='test' and not lock.exists(): raise ValueError('freeze validation first')
    with Model() as model:
        result=evaluate(model,load(split))
    save(OUT/f'block_{split}.json',result)
    report={k:{d:pooled(rows,d) for d in ('code','general')} for k,rows in result.items()}
    save(OUT/f'summary_{split}.json',report)
    if split=='val':
        key=min((k for k in report if k.startswith('Cg-')),key=lambda k:
                report[k]['code']/report['R']['code']+max(0.,report[k]['general']/report['R']['general']-1))
        _,stage,budget=key.split('-')
        selection=dict(pilots=pilots(),stage=stage,budget=int(budget),seed=42,methods=['R','Gg','Cg','C'])
        if lock.exists() and json.loads(lock.read_bytes())!=selection: raise ValueError('selection changed')
        save(lock,selection)
    choice=json.loads(lock.read_bytes())
    print(choice)
    for k in METHODS:
        print(k,report[k if k=='R' else f"{k}-{choice['stage']}-{choice['budget']}"])


if __name__=='__main__':
    if sys.argv[1]=='sensitivity':
        with Model() as model,torch.inference_mode():
            for tag in (2,3):
                result=evaluate(model,load('val'),tag)
                save(OUT/f'sensitivity_{tag}.json',{k:{d:pooled(rows,d) for d in ('code','general')} for k,rows in result.items()})
    else:
        main(sys.argv[1])
