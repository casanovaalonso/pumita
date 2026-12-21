"""Independent CPU readback check and held-out block comparison, no RTR weights."""
import sys,json,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from amd_q2 import ROOT,MODEL,OUT,SIZE,torch,safe_open,ExitStack,mx,quantize,activation,decode,rotate
from vk_engine import Device
import numpy as np


def gpu_check(bank,h64):
    device=Device([32<<20],'AMD Radeon RX 9070 XT',True)
    errors=[]
    try:
        rng=np.random.default_rng(42)
        ids=[0,1,42,174,268,321,384,420,510,511]
        raw=b''.join(bank[i*SIZE:(i+1)*SIZE] for i in ids)
        device.up[:len(raw)]=raw
        device.send(0,len(raw))
        src=len(raw)//4
        dst=src+40960
        for step,cols,rows in [(0,768,4096),(1,4096,768)]:
            x=rng.standard_normal((10 if step else 1,cols),dtype='f')
            device.up[:x.nbytes]=x.tobytes()
            device.send(src,x.nbytes)
            vector=src
            if h64:
                vector=dst+40960
                device.run('engine_h64',cols//64,len(x),src,vector,cols)
                x=rotate(torch.from_numpy(x)).numpy()
                np.testing.assert_array_equal(device.read(vector,x.size).reshape(x.shape),x)
            device.run('engine_q2',rows,10,0,vector,dst,step,SIZE//4)
            got=device.read(dst,10*rows).reshape(10,rows)
            for slot in range(10):
                a=slot*SIZE+step*(SIZE//2)
                b=np.frombuffer(raw,'u1',rows*cols//4,a)
                code=((b[:,None]>>np.array([0,2,4,6]))&3).reshape(rows,-1,64)
                scales=np.frombuffer(raw,'<f2',rows*cols//64,a+len(b)).reshape(rows,-1,1)
                ref=((code*2.-3)*scales).reshape(rows,cols)@x[slot if step else 0]
                errors.append(float(np.linalg.norm(ref-got[slot])/np.linalg.norm(ref)))
        if not np.isfinite(errors).all() or max(errors)>1e-5: raise AssertionError(errors)
    finally: device.close()
    return errors


@torch.inference_mode()
def main():
    report=ROOT/'results/amd-q2'
    h64='--rotate' in sys.argv
    tag='_h64' if h64 else ''
    info=json.loads((report/f'layer5{tag}.json').read_bytes())
    bank=(OUT/f'layer5{tag}.bin').read_bytes()
    assert len(bank)==512*SIZE and hashlib.sha256(bank).hexdigest()==info['sha256']
    errors=gpu_check(bank,h64)
    print('GPU maximum relative L2',max(errors),flush=True)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    source=ROOT/'build/domain'
    docs=[d for d in json.loads((source/'corpus.json').read_bytes()) if d['split']=='test']
    samples=[torch.load(source/(d['id']+'.pt'),weights_only=True,map_location='cpu') for d in docs]
    for r,d in zip(samples,docs):
        assert r['split']=='test' and r['revision']==info['revision'] and r['tokens']==[1]+d['tokens']
    def cat(k): return torch.cat([r[k] for r in samples]).to(device)
    z,g,ids=cat('z'),cat('g'),cat('ids').cpu()
    mixtures=[torch.zeros_like(z) for _ in range(3)]
    index=json.loads((MODEL/'consolidated.safetensors.index.json').read_bytes())['weight_map']
    with ExitStack() as stack:
        files={p:stack.enter_context(safe_open(MODEL/p,framework='pt',device='cpu')) for p in set(index.values())}
        def weight(key):
            k='layers.5.'+key+'.weight'
            return files[index[k]].get_tensor(k).to(device).float()
        for i in ids.unique().tolist():
            a,b=torch.where(ids==i)
            x=z[a]
            blob=bank[i*SIZE:(i+1)*SIZE]
            pairs=[]
            for j,(rows,cols) in enumerate([(4096,768),(768,4096)]):
                w=mx(files,index,i,j+1,device)
                baseline=quantize(rotate(w) if h64 else w,x[:0],0)[0][0]
                adapted=decode(blob[j*SIZE//2:(j+1)*SIZE//2],rows,cols).to(device)
                pairs.append((w,baseline,adapted))
            for j,(mix,w1,w2) in enumerate(zip(mixtures,*pairs)):
                transform=rotate if h64 and j else lambda t:t
                mix[a]+=g[a,b,None]*(transform(activation(transform(x)@w1.T))@w2.T)
        norm=weight('routed_expert_norm')
        up=weight('routed_expert_up_proj')
        shared=activation(cat('shared')@weight('shared_experts.w1').T)@weight('shared_experts.w2').T
        blocks=[(m*torch.rsqrt(m.square().mean(1,True)+1e-5)*norm)@up.T+shared for m in mixtures]
        results=[]
        for j,d in enumerate(docs):
            sl=slice(384*j,384*(j+1))
            row={k:d[k] for k in ('id','domain','repo')}
            for name,(ref,p,q) in [('mixture',mixtures),('block',blocks)]:
                row[name]=[float(t[sl].double().square().sum()) for t in (ref,p-ref,q-ref)]
            results.append(row)
    summary={}
    for domain in ('code','general'):
        for name in ('mixture','block'):
            data=np.array([r[name] for r in results if r['domain']==domain])
            ref,p,q=data.sum(0)
            pairs=data[np.random.default_rng(42).integers(6,size=(20000,6))].sum(1)
            summary[domain+'_'+name]=dict(nearest=p/ref,adapted=q/ref,improvement=1-q/p,
                 ci95=np.quantile(1-pairs[:,2]/pairs[:,1],[.025,.975]).tolist())
    print(summary)
    (report/f'heldout{tag}.json').write_text(json.dumps(dict(gpu=errors,docs=results,summary=summary),indent=2,allow_nan=False))

if __name__=='__main__': main()
