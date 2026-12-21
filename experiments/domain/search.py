"""Exact shared-candidate RTR2 row search, always preserving the published record layout."""
import itertools, time, hashlib
import torch
from .trace import Model,load,OUT,BUILD,save,codecs
from .moments import pilots,samples

METHODS=('R','P','G','C','Gg','Cg')
MASKS=torch.tensor([sum(1<<j for j in c) for n in (1,2) for c in itertools.combinations(range(8),n)])
 

def states(raw):
    return codecs.unpack_periodic_trellis_u32(raw.contiguous().view(torch.int32),raw.size(1)*4,(2,))


def mutate(raw,center,masks):
    result=raw.clone()
    result[:,center//8-1]^=(masks<<4).byte()
    result[:,center//8]^=(masks>>4).byte()
    return result


def window(raw,center,masks):
    # Bit coordinates are counted from LSB. Surrounding 12-bit states overlap.
    j=center//8
    block=sum(raw[:,j+i].long()<<((i+2)*8) for i in range(-2,2))
    changes=block[:,None]^(masks[None,:]<<12)
    shifts=torch.arange(2,20,2)
    return raw.size(1)*4-1-(center//2-8+shifts//2), (changes[:,:,None]>>shifts)&4095


def score(e,v,res,idx,delta):
    if v is None:
        return (delta*(delta-2*e[:,None,idx])).sum(-1)
    sub=v[:,idx]
    return (delta*((delta@(sub.T@sub))-2*(res@sub)[:,None,:])).sum(-1)


def parts(raw):
    rec=torch.frombuffer(bytearray(raw),dtype=torch.uint8)[None]
    return [x[0] for x in codecs.batch_parts(rec,768,4096,'rtr2')]


def pack(w1,s1,w2,s2):
    return b''.join(x.contiguous().numpy().tobytes() for x in (w1,s1,w2,s2))


def decoded(raw,table):
    return tuple(m[0] for m in codecs.decode_batch(torch.frombuffer(bytearray(raw),dtype=torch.uint8)[None],
                                                  768,4096,'rtr2',table=table))


def directions(i,w1,m,matched):
    corp={}
    for name,d in [('G','general'),('C','code')]:
        z,h,g=samples(load('cal',d),i,w1)
        corp[name]=(z if m==1 else h,g)
    count=min(len(g) for _,g in corp.values())
    vectors={'P':None}
    for name,(x,g) in corp.items():
        if matched:
            idx=torch.randperm(len(x),generator=torch.Generator().manual_seed(42))[:count]
            x,g=x[idx],g[idx]
        v=codecs.rotate(x).double()
        vectors[name]=v
        vectors[name+'g']=v*g.double()[:,None]
    return vectors


def boundaries(width,wide):
    base=[int(f'{i:05b}'[::-1],2) for i in range(1,32)]
    return [int(x*(width//16)/32)*32 for x in base] if wide else [x*32 for x in base if x*32<width*2]


def search(w,raw,scale,table,vs,budgets,limit=None,wide=False):
    if limit:
        raw,scale,w=raw[:limit],scale[:limit],w[:limit]
    raw=raw.contiguous().view(torch.uint8)
    base=states(raw)
    scale=scale.double()[:,None]
    table=table.double()
    e=codecs.rotate(w).double()-table[base]*scale
    res={k:e@v.T if v is not None else None for k,v in vs.items()}
    # A nested, equispaced set of interior word boundaries, ordered by bit reversal.
    centers=boundaries(w.size(1),wide)
    if max(budgets)>len(centers): raise ValueError('window budget')
    best={k:torch.zeros(len(raw),dtype=torch.double) for k in vs}
    codes={k:raw.clone() for k in vs}
    for j,c in enumerate(centers[:max(budgets)],1):
        idx,new=window(raw,c,MASKS)
        delta=(table[new]-table[base[:,idx]][:,None,:])*scale[:,:,None]
        for k,v in vs.items():
            value,which=score(e,v,res[k],idx,delta).min(1)
            use=value<best[k]
            best[k][use]=value[use]
            codes[k][use]=mutate(raw[use],c,MASKS[which[use]])
        if j in budgets:
            yield j,dict(R=raw,**{k:r.clone() for k,r in codes.items()})


def metrics(y,ref):
    err=(y.double()-ref.double()).square().sum()
    energy=ref.double().square().sum()
    return dict(mse=float(err/len(y)),relative=float(err/energy) if energy else None)


def run(i,m,budgets,matched=False,limit=None,wide=False):
    start=time.perf_counter()
    with Model() as model:
        published=model.record(i)
        fields=parts(published)
        if pack(*fields)!=published: raise ValueError('record')
        w1=model.mx(i,1,'cpu')
        w=w1 if m==1 else model.mx(i,2,'cpu')
        vs=directions(i,w1,m,matched)
        val={d:samples(load('val',d),i,w1) for d in ('code','general')}
        raw,scale=fields[2*m-2:2*m]
        tag=int(matched)+2*int(wide)
        for budget,candidates in search(w,raw,scale,model.table,vs,budgets,limit,wide):
            dest=BUILD/('pilot' if limit else 'weights')/str(i)/f'w{m}_{budget}_{tag}'
            dest.mkdir(parents=True,exist_ok=True)
            result={}
            for name,b in candidates.items():
                changed=raw.clone()
                changed[:len(b)]=b.view(torch.int32)
                out=list(fields)
                out[2*m-2]=changed
                blob=pack(*out)
                if len(blob)!=len(published) or (name=='R' and blob!=published): raise ValueError('size')
                (dest/(name+'.bin')).write_bytes(blob)
                reloaded=parts((dest/(name+'.bin')).read_bytes())
                if not all(torch.equal(a,b) for a,b in zip(out,reloaded)): raise ValueError('round trip')
                q=decoded(blob,model.table)[m-1][:len(b)]
                independent=codecs.rotate(model.table[states(b)]*scale[:len(b),None].float(),inverse=True)
                torch.testing.assert_close(q,independent,rtol=1e-5,atol=1e-6)
                scores={}
                for d,(z,h,g) in val.items():
                    x=z if m==1 else h
                    scores[d]=metrics((x@q.T)*g[:,None],(x@w[:len(b)].T)*g[:,None])
                result[name]=dict(changed=int((changed!=raw).any(1).sum()),sha256=hashlib.sha256(blob).hexdigest(),
                                  weights=metrics(q,w[:len(b)]),**scores)
            key=f'{"b3" if limit else "b4"}_{i}_w{m}_{budget}_{tag}'
            save(OUT/(key+'.json'),dict(rows=len(b),candidates=1+36*budget,seconds_cumulative=time.perf_counter()-start,variants=result))
            print(key,[round(result[k]['code']['relative'],7) for k in METHODS],flush=True)


if __name__=='__main__':
    import sys
    if 'sensitivity' in sys.argv:
        torch.set_num_threads(3)
        for i in pilots():
            for m in (2,1):
                for matched in (False,True): run(i,m,[16],matched,wide=True)
    elif 'full' in sys.argv:
        for i in pilots():
            for m in (2,1): run(i,m,[1,4,16])
    else:
        for match in (False,True): run(pilots()[0],2,[1,4,16],match,32)
