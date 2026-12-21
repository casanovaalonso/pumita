"""Uncentered router-weighted empirical second moments, normalized by all positions."""
import torch,json
from .trace import Model,load,OUT,save,arch


def moment(batches):
    a=None
    n=0
    for x,g,total in batches:
        if x.ndim!=2 or len(x)>total or g.shape!=(len(x),) or (g<0).any() or not (x.isfinite().all() and g.isfinite().all()):
            raise ValueError('moment batch')
        n+=total
        if not (g>0).any(): continue
        v=x*g[:,None]
        part=v.T@v
        a=part if a is None else a+part
    return None if a is None else a/n


def spectrum(x,g,y,h,total):
    v=x.double()*g.double()[:,None]
    u=y.double()*h.double()[:,None]
    gram=(v@v.T)/total
    e,q=torch.linalg.eigh((gram+gram.T)/2)
    if e.min() < -max(1e-14,float(e.max())*1e-9): raise ArithmeticError('negative eigenvalue')
    vals=e.flip(0).clamp_min(0)
    if not vals.sum(): return None
    fractions=vals.cumsum(0)/vals.sum()
    result=dict(n=len(g),trace=float(vals.sum()),minimum=min(0.,float(e.min())) if len(g)<x.shape[1] else float(e.min()),
                ess=float(g.double().square().sum()**2/g.double().pow(4).sum()))
    for t in (90,99,999):
        k=int((fractions<(t/100 if t<100 else .999)).sum())+1
        result[f'k{t}']=k
        basis=(v.T@q.flip(1)[:,:k])/(vals[:k]*total).sqrt()
        result[f'outside{t}']=float(1-(u@basis).square().sum()/u.square().sum()) if u.square().sum() else None
    return result


def samples(rows,i,w1):
    if len({r['split'] for r in rows})!=1: raise ValueError('mixed partitions')
    data=[]
    for r in rows:
        a,b=torch.where(r['ids']==i)
        data.append((r['z'][a],r['g'][a,b]))
    z,g=map(torch.cat,zip(*data))
    return z,arch.clamped_relu2(z@w1.T,routed=True),g


def pilots():
    return json.loads((OUT/'b1.json').read_bytes())['pilots']


def main():
    report={}
    with Model() as model:
        for i in pilots():
            w=model.mx(i,1,'cpu')
            for d in ('code','general'):
                cal=load('cal',d)
                val=load('val',d)
                x,a,g=samples(cal,i,w)
                y,b,h=samples(val,i,w)
                n=sum(len(v['ids']) for v in cal)
                for name,v,u in [('W1',x,y),('W2',a,b)]:
                    for weighted in (True,False):
                        tag=f'{i}/{d}/{name}/{weighted}'
                        report[tag]=spectrum(v,g if weighted else torch.ones_like(g),u,h if weighted else torch.ones_like(h),n)
                # Compare accumulated matrices and a held-out direct loss without centering.
                if i==pilots()[0]:
                    m=moment([(a[:31],g[:31],31),(a[31:],g[31:],n-31)])
                    md=moment([(a.double(),g.double(),n)])
                    err=float((m.double()-md).norm()/md.norm())
                    if err>1e-5: raise AssertionError(err)
                    b=b.double()
                    e=model.mx(i,2,'cpu')[:4].double()
                    count=sum(len(r['ids']) for r in val)
                    hv=moment([(b,h.double(),count)])
                    direct=((b@e.T)*h.double()[:,None]).square().sum()/count
                    traced=((e@hv)*e).sum()
                    torch.testing.assert_close(direct,traced,atol=1e-10,rtol=1e-10)
                    report[d]=dict(matrix_rel=err,direct=float(direct),trace=float(traced))
                print(i,d,len(g),len(h),report[f'{i}/{d}/W2/True'])
    save(OUT/'b2.json',report)


if __name__=='__main__': main()
