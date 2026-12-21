"""Same-session ABBA evaluation and Windows process memory sampling."""
import ctypes as C
import os
import threading
import time
import numpy as np
from eval28 import save
from ldlq_runtime import RUN


class Item(C.Structure):
    _fields_ = [('name',C.c_wchar_p),('status',C.c_uint32),('value',C.c_longlong)]


class Meter:
    def __init__(self,pid=None):
        # Optional for the historical monitor. Scoring imports this module too.
        import psutil

        self.process = psutil.Process(pid or os.getpid())
        self._process_gone = psutil.NoSuchProcess
        self.prefix = f'pid_{self.process.pid}_'
        self.peak = dict(rss=0,dedicated=None,shared=None)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.worker,daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def worker(self):
        pdh = C.WinDLL('pdh')
        q = C.c_void_p()
        counters = {}
        if pdh.PdhOpenQueryW(None,0,C.byref(q)) == 0:
            for tag in ('Dedicated','Shared'):
                c = C.c_void_p()
                path = r'\GPU Process Memory(*)'+'\\'+tag+' Usage'
                if pdh.PdhAddEnglishCounterW(q,path,0,C.byref(c))==0:
                    counters[tag.lower()] = c
        try:
            while True:
                mem = self.process.memory_info()
                self.peak['rss'] = max(self.peak['rss'],mem.rss)
                if counters and pdh.PdhCollectQueryData(q)==0:
                    for tag,c in counters.items():
                        size,count = C.c_uint(),C.c_uint()
                        args = c,0x400,C.byref(size),C.byref(count)
                        pdh.PdhGetFormattedCounterArrayW(*args,None)
                        if not size.value:
                            continue
                        buf = C.create_string_buffer(size.value)
                        if pdh.PdhGetFormattedCounterArrayW(*args,buf)==0:
                            items = (Item*count.value).from_buffer(buf)
                            values = [i.value for i in items if i.status in (0,1) and i.name.startswith(self.prefix)]
                            if values:
                                self.peak[tag] = max(self.peak[tag] or 0,sum(values))
                if self.stop.wait(.5):
                    break
        except self._process_gone:
            pass
        finally:
            if q:
                pdh.PdhCloseQuery(q)

    def __exit__(self,*args):
        self.stop.set()
        self.thread.join()


def trial(engine,tok,ids,forced):
    engine.reset()
    start = time.perf_counter()
    for j,t in enumerate(ids):
        scores = engine.step(t,head=j==len(ids)-1)
    first = int(scores.argmax())
    prefill = time.perf_counter()-start
    steps,output = [],[]
    eos = False
    for j in range(32):
        t = forced[j] if forced else int(scores.argmax())
        output.append(t)
        if not forced and t==tok.eos:
            eos = True
            break
        start = time.perf_counter()
        scores = engine.step(t)
        steps.append(time.perf_counter()-start)
    return dict(prompt=len(ids),prefill_s=prefill,ttft_s=prefill,first=first,eos=eos,ids=output,
                kind='forced' if forced else 'free',step_s=steps)


def benchmark(open_engine,tok,docs,modes):
    rows = []
    long_doc = next(d for d in docs if len(d['tokens'])>=544)
    for mode in modes:
        if mode=='ldlq':
            continue
        for cycle in range(3):
            for model in (mode,'ldlq','ldlq',mode):
                with Meter() as meter:
                    start = time.perf_counter()
                    with open_engine(model) as engine:
                        load = time.perf_counter()-start
                        traffic = sum(v[1]*40 for v in engine.overlay.values())+(28-len(engine.overlay))*33423360
                        samples = []
                        for n in (16,512):
                            ids = [1]+long_doc['tokens'][:n-1]
                            fixed = long_doc['tokens'][n-1:n+31]
                            for forced in (fixed,None):
                                samples.append(trial(engine,tok,ids,forced))
                rows.append(dict(pair=mode,model=model,cycle=cycle,load_s=load,expert_bytes_step=traffic,
                                 peaks=meter.peak,samples=samples))
                print('ABBA',len(rows),model,meter.peak,flush=True)
                save(RUN/'bench-progress.json',rows)
    summary = []
    for model in modes:
        subset = [r for r in rows if r['model']==model]
        peaks = {k:max((r['peaks'][k] for r in subset if r['peaks'][k] is not None),default=None)
                 for k in ('rss','dedicated','shared')}
        for n in (16,512):
            for kind in ('forced','free'):
                group = [s for r in subset for s in r['samples'] if s['prompt']==n and s['kind']==kind]
                steps = [x for s in group for x in s['step_s']]
                summary.append(dict(model=model,prompt=n,kind=kind,steps=len(steps),peaks=peaks,
                               load_s=float(np.median([r['load_s'] for r in subset])),
                               ttft_s=float(np.median([s['ttft_s'] for s in group])),
                               prefill_tps=n*len(group)/sum(s['prefill_s'] for s in group),
                               tps=len(steps)/sum(steps) if steps else None,
                               median_ms=float(np.median(steps)*1000) if steps else None,
                               p95_ms=float(np.percentile(steps,95)*1000) if steps else None))
    return dict(summary=summary,raw=rows)
