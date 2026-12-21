"""Independent state decoding, Vulkan dot products and fixed-route layer diagnostics."""
import numpy as np
from capture28 import GPU, MODEL, MOE, ROOT
from eval28 import save
from vk_engine import Device
from ldlq_runtime import RECORD, RUN, LDLQEngine, TABLE, read, sha

N = 4096*768


def cpu_states(blob):
    # Decode using groups of six consecutive little-endian symbols, without
    # sharing the GPU's word boundaries or bit-history recurrence.
    bits = np.unpackbits(np.frombuffer(blob,'u1',N//4),bitorder='little').reshape(-1,64,2)
    symbols = bits[:,:,0] + 2*bits[:,:,1]
    padded = np.pad(symbols,((0,0),(5,0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded,6,axis=1)
    return (windows @ np.array([1024,256,64,16,4,1],np.uint16)).ravel()


def parity(layers=MOE):
    raw = RUN/'layer7/tables.bin'
    if sha(raw)!=TABLE:
        raise ValueError('Invalid table')
    table = np.fromfile(raw,'<f4')
    dev = Device([32<<20],GPU,False)
    results = []
    try:
        table_at = RECORD//4
        src, dst, inspect = table_at+4096, table_at+8192, table_at+12288
        dev.up[:16384] = table.tobytes()
        dev.send(table_at,16384)
        for i in layers:
            rng = np.random.default_rng(42+i)
            chosen = [0,511,*rng.choice(np.arange(1,511),2,replace=False).tolist()]
            errors = []
            with (RUN/f'layer{i}/experts.bin').open('rb') as f:
                for expert in chosen:
                    f.seek(expert*RECORD)
                    record = f.read(RECORD)
                    dev.up[:RECORD] = record
                    dev.send(0,RECORD)
                    for step,cols in enumerate((768,4096)):
                        blob = record[step*(RECORD//2):]
                        states = cpu_states(blob)
                        scales = np.frombuffer(blob,'<f2',N//64,N//4).astype('f4')
                        w = (table[states].reshape(-1,64)*scales[:,None]).reshape(-1,cols)
                        x = rng.standard_normal(cols).astype('f4')
                        ref = (w.astype('f8')*x).sum(1)
                        dev.up[:x.nbytes] = x.tobytes()
                        dev.send(src,x.nbytes)
                        dev.run('engine_ldlq',len(w),1,0,src,dst,step,RECORD//4,table_at,inspect)
                        actual = dev.read(dst,len(w))
                        np.testing.assert_array_equal(dev.read(inspect,N,'<u4'),states)
                        np.testing.assert_allclose(actual,ref,rtol=3e-5,atol=2e-5)
                        errors.append(float(np.abs(actual-ref).max()))
            results.append(dict(layer=i,experts=chosen,states=N*len(errors),max_abs=max(errors)))
            print('Parity',results[-1],flush=True)
    finally:
        dev.close()
    return results


class FixedRoutes(LDLQEngine):
    """Run MXFP4 first, then replay identical gates, latent input and shared output."""
    def snapshot(self):
        return {key:self.dev.read(getattr(self,key),n) for key,n in (
            ('hidden',40960),('exout',7680),('mix',768),('normal',768),('routed',3072),('update',3072))}

    def experts(self,i,p):
        entry = self.overlay.pop(i)
        self.q2_layers.remove(i)
        try:
            super().experts(i,p)
            ref = self.snapshot()
            ids = self.dev.read(self.ids,10,'<u4')
        finally:
            self.overlay[i] = entry
            self.q2_layers.add(i)
        super().experts(i,p)
        actual = self.snapshot()
        self.coverage[i].update(ids.tolist())
        for key,x in ref.items():
            a = x.astype('f8')
            delta = actual[key]-a
            self.sums[i].setdefault(key,np.zeros(2,dtype='f8'))[:] += [np.sum(delta**2),np.sum(a**2)]
        # Keep the entire next prefix on the original trajectory.
        self.dev.up[:12288] = ref['update'].tobytes()
        self.dev.send(self.update,12288)


def local(docs):
    with FixedRoutes(MODEL,GPU,128) as engine:
        engine.sums = {i:{} for i in MOE}
        engine.coverage = {i:set() for i in MOE}
        for doc in docs:
            engine.reset()
            for j,t in enumerate([1]+doc['tokens'][:-1]):
                logits = engine.step(t,head=j==0)
                if j==0:
                    path = RUN/'dev/0.bin'
                    np.testing.assert_array_equal(logits,np.fromfile(path,'<f4',262144))
            print('Local',doc['id'],flush=True)
    layers = {}
    for i,metrics in engine.sums.items():
        layers[i] = dict(coverage=len(engine.coverage[i]),energy={k:v.tolist() for k,v in metrics.items()},
                         relative={k:float(n/d) if d else None for k,(n,d) in metrics.items()})
    summary = {}
    for k in next(iter(layers.values()))['relative']:
        pairs = [(r['relative'][k],i) for i,r in layers.items() if r['relative'][k] is not None]
        if pairs:
            values = [v for v,i in pairs]
            summary[k] = dict(median=float(np.median(values)),p95=float(np.percentile(values,95)),
                              worst=sorted(pairs,reverse=True)[:3])
    return dict(layers=layers,summary=summary,tokens=sum(len(d['tokens']) for d in docs))


if __name__ == '__main__':
    save(RUN/'pilot-parity.json',parity([7]))
