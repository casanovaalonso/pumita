"""One serial, resumable 28-layer validation. Never use a partial overlay for quality."""
import argparse
import ctypes
from datetime import datetime
import hashlib
import shutil
import sys
import time
import traceback

import numpy as np

from capture28 import GPU, MODEL, MOE, ROOT, Engine, sha
from eval28 import (Tekken, digest, save, validate, score, read_record, verify_record, seal_record,
                    aggregate, logsoft)
from infer import verify_overlay_checkpoint
from ldlq_bench import Meter, benchmark
from ldlq_checks import parity, local
from ldlq_report import quality, render, functional
from ldlq_runtime import RUN, LDLQEngine, read, RECORD
from ldlq_tasks import cases, isolate
from p7_journal import exclusive
from scale_eval import verified_dev

MODES = ('mx','ldlq','h64','rtr')
CONTROL = ROOT/'build/scale/x4'
MODELS = dict(mx=ROOT/'results/domain/model_sha256.json',ldlq=RUN/'model.json',
              h64=CONTROL/'manifest.json',rtr=ROOT/'refs/hf-pinned/manifest.json')
DATA_PIN = '207fa6ae90970772c046b92acc7f0cfa70c1465ffb65c3bf64ee5ea4048e699c'


def status(stage,**info):
    stamp = dict(stage=stage,time=datetime.now().isoformat(timespec='seconds'),**info)
    print(stamp,flush=True)
    save(RUN/'status.json',stamp)


def datasets():
    data = read(RUN/'data.json')
    docs = read(RUN/'confirmation.json')
    dev = verified_dev()
    tasks = read(RUN/'tasks.json')
    if (sha(RUN/'data.json')!=DATA_PIN or data['corpus']!=digest(docs) or data['dev']!=digest(dev)
            or data['tasks']!=digest(tasks) or data['tokenizer']!=sha(MODEL/'tekken.json')
            or len(tasks)!=364 or len({d['source'] for d in docs})!=76):
        raise ValueError('Dataset mismatch')
    validate(docs,dev+read(ROOT/'build/scale/x64/cal.json'))
    return dev,docs,tasks


def open_engine(mode):
    if mode not in MODES:
        raise ValueError(mode)
    engine = (LDLQEngine(MODEL,GPU,8192) if mode=='ldlq' else
              Engine(MODEL,GPU,8192,rtr='all' if mode=='rtr' else False))
    try:
        if mode=='h64':
            engine.use_h64(CONTROL)
        if (set(engine.overlay)!=(set() if mode=='mx' else set(MOE))
                or engine.q2_layers!=(set(MOE) if mode in ('h64','ldlq') else set())):
            raise ValueError('Incorrect layer coverage')
        if mode=='ldlq' and any(v[0].name!=str(RUN/f'layer{i}/experts.bin') for i,v in engine.overlay.items()):
            raise ValueError('Incorrect bank opened')
        return engine
    except BaseException:
        engine.close()
        raise


def freeze():
    paths = [ROOT/'tools'/f for f in ('vk_engine.py','capture28.py','eval28.py','vendor/lamq/tokenizer.py',
             'rtr28.py','scale_eval.py','infer.py')]+list(ROOT.glob('tools/ldlq*.py'))
    paths.extend([ROOT/'build/Release/nano_vulkan.dll',*sorted((ROOT/'build').glob('*.spv'))])
    config = dict(files={p.relative_to(ROOT).as_posix():sha(p) for p in paths},
                  models={k:sha(p) for k,p in MODELS.items()},gpu=GPU,context=8192,temperature=0,
                  data=DATA_PIN,python=sys.version,protocol=sha(ROOT/'docs/ldlq28.md'),weights=sha(RUN/'freeze.json'))
    pin = RUN/'evaluation.json'
    if pin.exists() and read(pin)!=config:
        raise ValueError('Do not mix results across different evaluation settings')
    if config['models']['h64']!=read(RUN/'freeze.json')['config']['h64']:
        raise ValueError('H64 control changed')
    if not pin.exists():
        save(pin,config)
    return digest(config)


def deterministic(engine,tokens):
    def prefix():
        engine.observer = None
        engine.reset()
        return [engine.step(t) for t in [1]+tokens[:2]]
    ref = prefix()
    for a,b in zip(ref,prefix(),strict=True):
        np.testing.assert_array_equal(a,b)
    engine.reset()
    return [-float(logsoft(y)[t]) for y,t in zip(ref,tokens[:3],strict=True)]


def boundary(engine,docs):
    engine.observer = None
    engine.reset()
    tokens = [1]+[t for d in docs for t in d['tokens']][:8191]
    for j,t in enumerate(tokens):
        engine.step(t,head=j in (2047,2048,8191))
        if (j+1)%1024==0:
            status('context',position=j+1)
    if engine.position!=8192:
        raise ValueError('Short context')
    try:
        engine.step(1)
    except ValueError:
        engine.reset()
        return dict(accepted=8192,rejected=8193)
    raise ValueError('Context overflow permitted')


def evaluate(stage,docs,config):
    dest = RUN/stage
    records = {}
    for mode in MODES:
        folder = dest/mode
        folder.mkdir(exist_ok=True,parents=True)
        status(stage,mode=mode,action='load')
        rows = records[mode] = []
        with open_engine(mode) as engine:
            first = deterministic(engine,docs[0]['tokens'])
            count = 0
            for j,d in enumerate(docs):
                base = dest/f'{j}.bin'
                file = folder/f'{j}.json'
                binding = dict(mode=mode,config=config,document=digest(d))
                if mode!='mx' and records['mx'][j]['cache']!=sha(base):
                    raise ValueError('Reference changed')
                if file.exists():
                    row = read_record(file)
                else:
                    if mode=='mx' and shutil.disk_usage(dest).free < (6<<30)+1050816*len(d['tokens']):
                        raise OSError('Insufficient free disk for FP32 scores')
                    engine.reset()
                    row = seal_record(score(engine,d,base,mode=='mx'),binding)
                verify_record(row,binding,base,d)
                if mode=='mx' and any(r['kl']!=0 or r['top1']!=1 or r['overlap']!=1 for r in row['rows']):
                    raise ValueError('Reference self-comparison mismatch')
                if not j:
                    np.testing.assert_allclose(first,[r['nll'] for r in row['rows'][:3]],atol=1e-10,rtol=0)
                if not file.exists():
                    save(file,row)
                rows.append(row)
                count += len(row['rows'])
                status(stage,mode=mode,documents=j+1,positions=count)
                if stage=='dev' and count==1024:
                    rate = aggregate([r for doc in rows for r in doc['rows']])['steps_s']
                    save(folder/'projection.json',dict(rate=rate,seconds_for_50k=50000/rate))
            print(mode,aggregate([r for doc in rows for r in doc['rows']]),flush=True)
    save(RUN/(stage+'-quality.json'),quality(records))
    render()


def checked_stage(name, fn, config):
    path = RUN/(name+'.json')
    stamp = RUN/(name+'.done.json')
    if stamp.exists():
        if read(stamp)!=dict(config=config,sha=sha(path)):
            raise ValueError(name)
        return
    status(name)
    save(path,fn())
    save(stamp,dict(config=config,sha=sha(path)))


def validate_all():
    dev,docs,tasks = datasets()
    tok = Tekken(MODEL)
    status('integrity')
    verify_overlay_checkpoint(MODEL)
    config = freeze()
    checked_stage('parity',parity,config)
    evaluate('dev',dev,config)
    checked_stage('local',lambda:local(dev),config)
    def full_context():
        with open_engine('ldlq') as engine:
            return boundary(engine,docs)
    checked_stage('context',full_context,config)
    evaluate('confirmation',docs,config)
    checked_stage('bench',lambda:benchmark(open_engine,tok,docs,MODES),config)
    render()
    results = {}
    for mode in MODES:
        status('functional',mode=mode)
        with open_engine(mode) as engine:
            results[mode] = cases(engine,mode,tok,tasks,config)
    save(RUN/'functional.json',functional(results))
    render()
    pending = sum(r['result']=='pending' for group in results.values() for r in group)
    if freeze()!=config:
        raise ValueError('Settings changed during validation')
    status('incomplete' if pending else 'complete',pending=pending,report=sha(RUN/'report.md'))


def wait_for_conversion(pid):
    import psutil

    process = psutil.Process(pid)
    if 'tools/ldlq28.py' not in ' '.join(process.cmdline()).replace(chr(92),'/'):
        raise ValueError('Wrong quantizer process')
    with Meter(pid) as meter:
        while process.is_running():
            banks = read(RUN/'progress.json') if (RUN/'progress.json').exists() else []
            done = {r['layer'] for r in banks}
            layer = next((i for i in MOE if i not in done),None)
            count = len(list((RUN/'pending'/str(layer)).glob('e*.rec')))
            status('conversion',verified=len(done),layer=layer,experts=count,peaks=meter.peak)
            time.sleep(60)
    save(RUN/'conversion-memory.json',dict(peaks=meter.peak,sampling='500 ms after monitor startup'))
    if not (RUN/'model.json').exists():
        raise ValueError('Conversion interrupted. See build.err and resume ldlq28.py.')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--wait-pid',type=int)
    args = parser.parse_args()
    with exclusive(RUN/'pending'):
        try:
            if sys.platform=='win32':
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            datasets()
            if args.wait_pid:
                wait_for_conversion(args.wait_pid)
            validate_all()
        except BaseException:
            status('incomplete',reason=traceback.format_exc()[-2000:])
            raise
