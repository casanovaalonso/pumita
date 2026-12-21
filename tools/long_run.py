"""Sequential H64 data × search-depth experiment. Restart with the same command."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from scale_eval import BASE, RUN, ROOT, ENGLISH, verified_dev, start
from eval28 import validate, evaluate, save, digest, sha, verify_record, read_record, evaluation_metrics

LOG=ROOT/'build/long-run-v2'


def read(path):
    return json.loads(path.read_bytes())


def folder(n,s):
    p=BASE/f'x{n}'
    return p if s==4 else p/f'steps{s}'


def label(n,s):
    return f'x{n}-s{s}'


def status(stage,**data):
    info=dict(stage=stage,updated=time.strftime('%Y-%m-%d %H:%M:%S'),pid=os.getpid(),**data)
    save(LOG/'status.json',info)
    print(info,flush=True)


def call(stage,*args):
    status(stage)
    with (LOG/(stage+'.log')).open('a',encoding='utf8') as out:
        subprocess.run([sys.executable,'-B','-u','-X','utf8',*args],cwd=ROOT,
                       stdout=out,stderr=subprocess.STDOUT,check=True)


def compare(control,candidate):
    def scores(r):
        return [r['metrics']['nll'],r['metrics']['kl']]
    a,b=control['documents'],candidate['documents']
    if [r['id'] for r in a]!=[r['id'] for r in b] or len(a)!=16 or any(r['metrics']['tokens']!=128 for r in a+b):
        raise ValueError('Pairing requires frozen English DEV')
    x,y=[np.array(list(map(scores,docs))) for docs in (a,b)]
    idx=np.random.default_rng(42).integers(0,len(a),size=(10000,len(a)))
    def delta(u,v):
        return np.stack((np.expm1(v[...,0]-u[...,0]),v[...,1]/u[...,1]-1),axis=-1)*100
    changes=delta(x.mean(0),y.mean(0))
    ci=np.percentile(delta(x[idx].mean(1),y[idx].mean(1)),[2.5,97.5],axis=0)
    return dict(ppl_pct=float(changes[0]),kl_pct=float(changes[1]),
                ppl_ci95=ci[:,0].tolist(),kl_ci95=ci[:,1].tolist(),
                domains={k:delta(np.array([control['metrics'][k][v] for v in ('nll','kl')]),
                                 np.array([candidate['metrics'][k][v] for v in ('nll','kl')])).tolist()
                         for k in ('code','docs','math','general')})


def advances(change):
    # Negative changes are improvements. Use the same rule for each matched step count.
    return min(change['kl_pct'],change['ppl_pct'])<=-1 and max(change['kl_pct'],change['ppl_pct'])<=1


def summary(directory):
    identity=sha(directory/'manifest.json')
    tag='h64-'+identity[:16]
    result=read_record(RUN/(tag+'.json'))
    if result['manifest']!=identity or not result['reset_checked']:
        raise ValueError('Model binding')
    docs=verified_dev()
    config=sha(RUN/'input.json')
    records=[]
    for j,d in enumerate(docs):
        r=read_record(RUN/tag/f'{j}.json')
        verify_record(r,dict(mode='h64',model=identity,config=config,document=digest(d)),
                      RUN/f'{j}.bin',d)
        records.append(r)
    if any(result.get(key)!=value for key,value in evaluation_metrics(records).items()):
        raise ValueError('Changed summary')
    return result


def ensure_capacity(gib):
    if shutil.disk_usage(BASE).free<gib*(1<<30):
        raise RuntimeError(f'Need {gib} GiB free before this stage, including reserve')


def run_case(n,s):
    key=label(n,s)
    d=folder(n,s)
    cal=read(BASE/f'x{n}'/'cal.json')
    validate(verified_dev(),cal)
    if not (BASE/f'x{n}'/'capture.json').exists():
        ensure_capacity(64)
        call(f'capture-{n}','tools/scale_capture.py',str(n))
    if not (d/'manifest.json').exists():
        ensure_capacity(44)
        call('build-'+key,'tools/scale_bank.py',str(n),'--steps',str(s))
    meta=read(d/'manifest.json')
    if (meta['steps']!=s or meta['positions']!=3456*n or
            meta['capture']!=sha(BASE/f'x{n}'/'capture.json') or
            read(BASE/f'x{n}'/'capture.json')['corpus']!=digest(cal)):
        raise ValueError('Recipe mismatch')
    call('check-'+key,'-c',"import sys; sys.path.insert(0,'tests'); from check_h64_28 import main; "
         "from pathlib import Path; main(Path(sys.argv[1]))",str(d))
    parity=read(d/'parity.json')
    if parity['manifest']!=sha(d/'manifest.json') or sum(x['comparisons'] for x in parity['layers'].values())!=560:
        raise ValueError('Incomplete parity checks')
    call('eval-'+key,'tools/long_run.py','--score',str(n),str(s))
    result=summary(d)
    save(LOG/(key+'.json'),result)
    return result


def wait_capture(pid):
    import ctypes as c
    win=c.WinDLL('kernel32',use_last_error=True)
    win.OpenProcess.restype=c.c_void_p
    handle=win.OpenProcess(0x00100000|0x1000,False,pid)
    if not handle:
        raise c.WinError(c.get_last_error())
    code=c.c_ulong()
    try:
        status('capture-16',capture_pid=pid,log='build/long-capture16.log')
        if win.WaitForSingleObject(c.c_void_p(handle),0xffffffff)!=0:
            raise c.WinError(c.get_last_error())
        if not win.GetExitCodeProcess(c.c_void_p(handle),c.byref(code)) or code.value:
            raise RuntimeError('Capture failed. Check build/long-capture16.err')
    finally:
        win.CloseHandle(c.c_void_p(handle))
    if not (BASE/'x16'/'capture.json').exists():
        raise RuntimeError('Incomplete capture')


def run(pid=None):
    report={}
    for n,d in [(1,ENGLISH),(4,folder(4,4))]:
        report[label(n,4)]=summary(d)
    changes={'data-1-4':compare(report['x1-s4'],report['x4-s4'])}
    def record():
        save(LOG/'comparison.json',dict(metrics={k:v['metrics'] for k,v in report.items()},changes=changes))
    record()
    if pid:
        wait_capture(pid)
    for n,s in [(16,4),(4,16),(16,16)]:
        key=label(n,s)
        report[key]=run_case(n,s)
        if n==16:
            changes[f'data-4-16-s{s}']=compare(report[label(4,s)],report[key])
        if s==16:
            changes[f'search-x{n}']=compare(report[label(n,4)],report[key])
        record()
    candidates=[s for s in (4,16) if advances(changes[f'data-4-16-s{s}'])]
    if candidates:
        s=min(candidates,key=lambda s:report[label(16,s)]['metrics']['all']['kl'])
        report[label(64,s)]=run_case(64,s)
        changes[f'data-16-64-s{s}']=compare(report[label(16,s)],report[label(64,s)])
        record()
    status('completed',cases=list(report),x64=bool(candidates))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--score',nargs=2,type=int)
    parser.add_argument('--await-capture',type=int)
    args=parser.parse_args()
    LOG.mkdir(exist_ok=True)
    if args.score:
        docs=verified_dev()
        start(docs)
        evaluate('h64',docs,RUN,folder(*args.score),True)
    else:
        import msvcrt
        lock=(LOG/'runner.lock').open('a+b')
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(args.await_capture)
        except Exception as exc:
            status('failed',error=str(exc))
            raise
