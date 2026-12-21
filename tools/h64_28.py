"""Build the full H64 network from original MXFP4 and captured Vulkan inputs."""
import json
import time
from contextlib import ExitStack
from amd_q2 import torch, safe_open, mx, activation, rotate, quantize, pack, decode, SIZE, REV
from capture28 import documents, MODEL, destination, ROOT, sha, MOE, np, capture_identity, verify_trace


def write_json(path, obj):
    tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def load_traces(directory):
    traces=[]
    hashes={}
    docs=documents(directory)
    identity=capture_identity(docs)
    for d in docs:
        path=directory/(d['id']+'.npz')
        verify_trace(path,identity)
        hashes[d['id']]=sha(path)
        with np.load(path,allow_pickle=False) as data:
            z,ids,g=data['z'],data['ids'],data['g']
            if (data['tokens'].tolist()!=[1]+d['tokens'] or data['layers'].tolist()!=list(MOE)
                    or z.shape!=(len(d['tokens']),28,768) or ids.shape!=(*z.shape[:2],10)
                    or ids.dtype!=np.int32 or g.shape!=ids.shape or not np.isfinite(z).all() or not z.any(axis=-1).all()
                    or np.any((ids<0)|(ids>=512)) or np.any(np.diff(np.sort(ids),axis=-1)==0)
                    or np.any(g<0) or not np.allclose(g.sum(-1),3.16,atol=1e-5)):
                raise ValueError(path)
            traces.append((torch.from_numpy(z),torch.from_numpy(ids)))
    return hashes,torch.cat([x for x,_ in traces]),torch.cat([x for _,x in traces])


@torch.inference_mode()
def bank(layer,z,ids,files,index,recipe,directory,router_g=None):
    dest=directory/f'layer{layer}.bin'
    report=dest.with_suffix('.json')
    if dest.exists() and report.exists():
        r=json.loads(report.read_bytes())
        if (r['recipe']==recipe and r['layer']==layer and dest.stat().st_size==512*SIZE
                and sha(dest)==r['sha256']):
            return r
    if dest.exists() or report.exists():
        raise ValueError(f'Preserving incompatible or incomplete bank {dest}. Use a separate recipe directory.')
    start=time.perf_counter()
    tmp=dest.with_suffix('.tmp')
    counts=[]
    search=None
    if 'p1' in recipe:
        from p1 import Search,optimize
        from p1_router import expert_samples
        search=Search(**recipe['p1'])
        if search.steps!=recipe['steps'] or router_g is None:
            raise ValueError('Missing P1 weights or inconsistent steps')
    with tmp.open('wb') as f:
        for i in range(512):
            if search is None:
                x=z[(ids==i).any(1)].to('cuda')
            else:
                x,g=expert_samples(z,ids,router_g,i)
                x,g=x.to('cuda'),g.to('cuda')
            counts.append(len(x))
            for m in (1,2):
                w=mx(files,index,i,m,'cuda',layer)
                if search is None:
                    _,(q,s)=quantize(rotate(w),rotate(x),recipe['steps'])
                else:
                    q,s=optimize(rotate(w),rotate(x),g,search)
                if not torch.isfinite(s).all() or not (s>0).all():
                    raise ValueError((layer,i,m))
                b=pack(q,s)
                if len(b)!=SIZE//2:
                    raise ValueError('H64 record length')
                torch.testing.assert_close(decode(b,*w.shape),q.cpu(),rtol=0,atol=0)
                f.write(b)
                if m==1:
                    x=activation(x@w.T)
    if tmp.stat().st_size!=512*SIZE or sum(counts)!=len(ids)*10:
        raise ValueError('Incomplete layer')
    digest=sha(tmp)
    tmp.replace(dest)
    r=dict(layer=layer,sha256=digest,recipe=recipe,seconds=time.perf_counter()-start,
           counts=counts,uncalibrated=counts.count(0))
    write_json(report,r)
    return r


def main():
    directory=destination()
    if (directory/'manifest.json').exists():
        raise FileExistsError('Protected H64 control. Use a new recipe directory.')
    hashes,z,ids=load_traces(directory)
    index=json.loads((MODEL/'consolidated.safetensors.index.json').read_bytes())['weight_map']
    shards=json.loads((ROOT/'results/domain/model_sha256.json').read_bytes())
    if set(index.values())!=set(shards):
        raise ValueError('Unexpected shard list')
    for name,digest in shards.items():
        if sha(MODEL/name)!=digest:
            raise ValueError(name)
    recipe=dict(format='h64-v1',revision=REV,steps=4,traces=hashes,
                quantizer=sha(ROOT/'tools/amd_q2.py'),builder=sha(ROOT/'tools/h64_28.py'),
                device=torch.cuda.get_device_name(0),torch=torch.__version__)
    banks=[]
    with ExitStack() as stack:
        files={p:stack.enter_context(safe_open(MODEL/p,framework='pt',device='cpu')) for p in shards}
        for j,i in enumerate(MOE):
            r=bank(i,z[:,j],ids[:,j],files,index,recipe,directory)
            print(j+1,i,r['seconds'],r['uncalibrated'],flush=True)
            banks.append({k:v for k,v in r.items() if k not in ('recipe','counts')})
    write_json(directory/'manifest.json',dict(**recipe,banks=banks,positions=len(z),shards=shards))


if __name__=='__main__':
    main()
