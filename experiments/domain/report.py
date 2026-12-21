"""Paired inference over repositories or problems, never over individual tokens."""
from pathlib import Path
from collections import Counter
import json
import numpy as np

OUT=Path(__file__).resolve().parents[2]/'results/domain'
METHODS=('R','P','G','C','Gg','Cg')


def paired(a,b):
    if not len(a) or len(a)!=len(b): raise ValueError('incomplete pairs')
    diff=np.subtract(np.asarray(a,float),np.asarray(b,float))
    idx=np.random.default_rng(42).integers(len(a),size=(20000,len(a)))
    return dict(n=len(a),delta=float(diff.mean()),ci95=np.quantile(diff[idx].mean(1),[.025,.975]).tolist())


def interval(rows,controls,domain,stage):
    def arrays(data):
        scores=[d[stage] for d in data if d['domain']==domain]
        return np.array([[x['mse'],x['mse']/x['relative']] for x in scores])
    assert [r['repo'] for r in rows]==[r['repo'] for r in controls]
    a,b=arrays(rows),arrays(controls)
    np.testing.assert_allclose(a[:,1],b[:,1],rtol=1e-8)
    idx=np.random.default_rng(42).integers(len(a),size=(20000,len(a)))
    # Denominators are shared, so the ratio of pooled relative errors cancels them.
    diff=100*(a[:,0][idx].sum(1)/b[:,0][idx].sum(1)-1)
    return dict(n=len(a),delta_pct=float(100*(a[:,0].sum()/b[:,0].sum()-1)),ci95=np.quantile(diff,[.025,.975]).tolist())


def load(name):
    return json.loads((OUT/(name+'.json')).read_bytes())


def block():
    selection=load('selection')
    suffix=f"-{selection['stage']}-{selection['budget']}"
    data=load('block_test')
    groups={v:data[v+suffix if v!='R' else 'R'] for v in METHODS}
    return {f'{a}-{b}':{d:{stage:interval(groups[a],groups[b],d,stage)
                 for stage in ('mixture','norm','projection','block')} for d in ('code','general')}
            for a,b in [('Cg','Gg'),('Cg','R'),('Cg','C'),('C','G'),('C','R')]}


def model(data,methods=METHODS):
    result={}
    for domain in ('code','general','tasks'):
        rows=[r for r in data if r.get('domain','tasks')==domain]
        groups={v:sorted([r for r in rows if r['variant']==v],key=lambda r:r['id']) for v in methods}
        original=groups['R']
        n=10 if domain=='tasks' else 6
        if len({r['id'] for r in original})!=n: raise ValueError('missing results')
        metrics={}
        for v,group in groups.items():
            assert [r['id'] for r in group]==[r['id'] for r in original]
            info=dict(hits=np.sum([r['hits'] for r in group],0).tolist(),
                      no_hits=sum(not sum(r['hits']) for r in group))
            if domain=='tasks':
                info.update(compiled=sum(r['compiled'] for r in group),passed=sum(r['passed'] for r in group),
                            reasons=dict(Counter(r['reason'] for r in group)))
            else:
                if len({r['repo'] for r in group})!=6: raise ValueError('duplicate repository')
                for r,ref in zip(group,original):
                    if r['routes']!=ref['routes'] or r['tokens']!=24: raise ValueError('route drift')
                    if not sum(r['hits']) and r['nll']!=ref['nll']: raise ValueError('nonzero change without exposure')
                nll=np.mean([r['nll'] for r in group])
                info.update(nll=float(nll),ppl=float(np.exp(nll)),by_language={
                    lang:[r['nll'] for r in group if r['lang']==lang] for lang in ('cpp','python','rust')})
            metrics[v]=info
        scores={}
        for a,b in [('Cg','Gg'),('Cg','R'),('Cg','C'),('C','G'),('C','R')]:
            if a in groups and b in groups:
                for key in (('passed','compiled') if domain=='tasks' else ('nll',)):
                    scores[f'{a}-{b}-{key}']=paired(*[[r[key] for r in groups[m]] for m in (a,b)])
        result[domain]=dict(variants=metrics,paired=scores)
    return result


if __name__=='__main__':
    data=load('b5')+load('b5_controls')
    report=dict(block=block(),model=model(data))
    (OUT/'paired.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['block']['Cg-Gg']['code']['block'])
    for domain,r in report['model'].items():
        print(domain,r['paired'])
