"""Audit the chosen records and preserve portable XOR deltas, without touching the model."""
import hashlib,json,zlib
import torch
import numpy as np
from .trace import Model,load,OUT,save
from .block import record
from .search import parts,decoded,METHODS
from .moments import moment,samples,pilots


def edits(a,b):
    if a.shape!=b.shape: raise ValueError('record shape')
    diff=(a.view(torch.uint8)^b.view(torch.uint8)).numpy()
    changes=np.unpackbits(diff,axis=1,bitorder='little')
    count=changes.sum(axis=1)
    if count.max()>2: raise ValueError('candidate exceeds bit budget')
    rows,bit=np.nonzero(changes)
    if np.any((bit+4)%32>=8) or np.any((rows[1:]==rows[:-1]) & (np.diff((bit+4)//32)!=0)):
        raise ValueError('different windows')
    return int(np.count_nonzero(count)),int(count.sum())


def xor(a,b):
    if len(a)!=len(b): raise ValueError('record size')
    return (np.frombuffer(a,'u1')^np.frombuffer(b,'u1')).tobytes()


def main():
    s=json.loads((OUT/'selection.json').read_bytes())
    summary={}
    dest=OUT/'patches'
    dest.mkdir(exist_ok=True)
    with Model() as model:
        w1=model.mx(pilots()[0],1,'cpu')
        w2=model.mx(pilots()[0],2,'cpu')
        for i in pilots():
            source=model.record(i)
            original=parts(source)
            for k in METHODS:
                blob=record(i,k,s['budget'],s['stage'])
                if k=='R' and source!=blob: raise ValueError('published version mismatch')
                packed=parts(blob)
                if any(not torch.equal(packed[j],original[j]) for j in (1,3)): raise ValueError('scales')
                path=dest/f'{k}-{i}.xor.z'
                path.write_bytes(zlib.compress(xor(source,blob),9))
                restored=xor(source,zlib.decompress(path.read_bytes()))
                if restored!=blob: raise ValueError('patch')
                summary[f'{k}-{i}']=dict(sha256=hashlib.sha256(blob).hexdigest(),
                    W1=edits(original[0],packed[0]),W2=edits(original[2],packed[2]),bytes=len(blob))
        i=pilots()[0]
        q=decoded(record(i,'Cg',s['budget'],s['stage']),model.table)[1]
        rows=load('val','code')
        _,x,g=samples(rows,i,w1)
        n=sum(len(d['ids']) for d in rows)
        e=(w2.double()-q.double())[:32]
        h=moment([(x.double(),g.double(),n)])
        direct=float(((x.double()@e.T)*g.double()[:,None]).square().sum()/n)
        trace=float(((e@h)*e).sum())
        if not np.isclose(direct,trace,rtol=1e-10,atol=1e-10): raise AssertionError('trace mismatch')
        summary['check']=dict(direct=direct,trace=trace)
    counts={}
    for split in ('cal','val','test'):
        for r in load(split):
            counts[r['id']]=torch.bincount(r['ids'].flatten(),minlength=512).tolist()
    save(OUT/'coverage.json',counts)
    save(OUT/'audit.json',summary)
    print(summary['check'])


if __name__=='__main__': main()
