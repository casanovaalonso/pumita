"""Original MXFP4 -> independent 2-bit weights for Vulkan. First routed layer."""
import argparse,hashlib,json,time
from pathlib import Path
from contextlib import ExitStack
import torch
from safetensors import safe_open

ROOT=Path(__file__).resolve().parents[1]
MODEL=Path.home()/'Documents/models/NemoChonk-Nano-95B-A7B-Preview'
OUT=ROOT/'build/amd-q2'
REV='8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07'
SIZE=1769472
torch.set_num_threads(4)


def mx(files,index,i,m,device,layer=5):
    key=f'layers.{layer}.experts.{i}.w{m}.weight'
    def read(k): return files[index[k]].get_tensor(k).to(device)
    b,s=read(key),read(key+'_scale')
    if (s==255).any(): raise ValueError(key)
    scales=torch.where(s==0,0x00400000,s.int()<<23).view(torch.float32)
    lut=torch.tensor([0.,.5,1.,1.5,2.,3.,4.,6.,-0.,-.5,-1.,-1.5,-2.,-3.,-4.,-6.],device=device)
    codes=torch.stack((b&15,b>>4),-1).long().reshape(*s.shape,32)
    return (lut[codes]*scales[...,None]).flatten(-2)


def rotate(x):
    n=x.size(1)
    if not len(x): return x
    j=torch.arange(1,n+1,device=x.device,dtype=torch.long)
    sign=1.-2.*((((j*2654435761)^(j*j*2246822519))>>31)&1).float()
    y=(x*sign).view(len(x),64,n//64).transpose(1,2).contiguous()
    for k in (1,2,4,8,16,32):
        a,b=y.view(-1,2,k).unbind(1)
        y=torch.stack((a+b,a-b),1)
    return y.reshape_as(x)*.125


def objective(e,x):
    return ((e@x.T).square().sum()+0.1*x.square().sum()/x.size(1)*e.square().sum()).item()


def quantize(w,x,steps):
    # Uniform symmetric Q2. Alternate nearest code and least-squares scale.
    v=w.reshape(len(w),-1,64)
    s=v.square().mean(-1,True).sqrt().clamp_min(2**-24)*.5
    def levels(s): return ((v/s+3)*.5).round().clamp(0,3)*2-3
    for _ in range(4):
        a=levels(s)
        s=((v*a).sum(-1,True)/a.square().sum(-1,True)).clamp_min(2**-24)
    s=s.half().float()
    q=(levels(s)*s).reshape_as(w)
    initial=(q,s)
    if not len(x) or not steps: return initial,initial
    return initial,(coordinate_steps(w,x,q,s,steps),s)


def coordinate_steps(w,x,q,s,steps,accepted=None):
    """Continue greedy search from an existing grid without resetting its codes."""
    if not len(x) or not steps: return q
    # Penalize error along observed directions. Positive ridge limits drift
    # in directions missing from a low-rank calibration sample.
    ridge=.1*x.square().sum()/x.size(1)
    diagonal=x.square().sum(0)+ridge
    width=(2*s).expand(-1,-1,64).reshape_as(w)
    q=q.clone()
    row=torch.arange(len(w),device=w.device)
    for _ in range(steps):
        e=w-q
        gradient=(e@x.T)@x+ridge*e
        # Exact loss reduction for a single adjacent level move per row.
        sign=gradient.sign()
        gain=width*(2*gradient.abs()-width*diagonal)
        gain.masked_fill_(q*sign>=1.5*width,0)
        best,col=gain.max(1)
        q[row,col]+=width[row,col]*sign[row,col]*(best>0)
        if accepted is not None:
            accepted.append((best>0).sum())
    return q


def pack(q,s):
    code=((q.view(len(q),-1,64)/s+3)*.5).round().byte().view(-1,4)
    packed=code[:,0]|(code[:,1]<<2)|(code[:,2]<<4)|(code[:,3]<<6)
    return packed.cpu().numpy().tobytes()+s.half().cpu().numpy().tobytes()


def decode(blob,rows,cols):
    n=rows*cols//4
    b=torch.frombuffer(bytearray(blob),dtype=torch.uint8)
    q=torch.stack([(b[:n]>>j)&3 for j in (0,2,4,6)],1).float().view(rows,-1,64)
    return ((q*2-3)*b[n:].view(torch.float16).float().view(rows,-1,1)).reshape(rows,cols)


def traces(split):
    src=ROOT/'build/domain'
    manifest=json.loads((ROOT/'results/domain/b1.json').read_bytes())
    corpus=(src/'corpus.json').read_bytes()
    if hashlib.sha256(corpus).hexdigest()!=manifest['corpus_sha256']: raise ValueError('Corpus mismatch')
    rows=[]
    for d in json.loads(corpus):
        if d['split']!=split or d['domain']!='code': continue
        r=torch.load(src/(d['id']+'.pt'),weights_only=True,map_location='cpu')
        if (r['revision']!=REV or r['layer']!=5 or r['split']!=split or r['domain']!='code'
                or r['tokens']!=[1]+d['tokens'] or r['id']!=d['id']): raise ValueError('Trace mismatch')
        rows.append(r)
    return tuple(torch.cat([r[k] for r in rows]) for k in ('z','ids','g'))


def activation(x):
    return (16*torch.tanh(x/16)).relu().square()


@torch.inference_mode()
def build(args):
    device='cuda' if torch.cuda.is_available() else 'cpu'
    start=time.perf_counter()
    index=json.loads((args.model/'consolidated.safetensors.index.json').read_bytes())['weight_map']
    for shard in set(index.values()):
        meta=args.model/'.cache/huggingface/download'/(shard+'.metadata')
        if meta.read_text().splitlines()[0]!=REV:
            raise ValueError(f'Checkpoint revision mismatch for {shard}')
    z,ids,_=traces('cal')
    zv,iv,gv=traces('val')
    OUT.mkdir(exist_ok=True,parents=True)
    stats=[]
    tag='pilot' if args.pilot else 'layer5'
    if args.rotate: tag+='_h64'
    tmp=OUT/(tag+'.tmp')
    with ExitStack() as stack:
        files={p:stack.enter_context(safe_open(args.model/p,framework='pt',device='cpu')) for p in set(index.values())}
        out=stack.enter_context(tmp.open('wb'))
        for i in ([174] if args.pilot else range(512)):
            x=z[(ids==i).any(1)].to(device)
            r,c=torch.where(iv==i)
            val=zv[r].to(device)
            w1,w2=[mx(files,index,i,m,device) for m in (1,2)]
            transform=rotate if args.rotate else lambda x:x
            p1,a1=quantize(transform(w1),transform(x),args.steps)
            h=activation(x@w1.T)
            p2,a2=quantize(transform(w2),transform(h),args.steps)
            blob=pack(*a1)+pack(*a2)
            if len(blob)!=SIZE: raise ValueError('record')
            for m,(q,s) in enumerate((a1,a2)):
                torch.testing.assert_close(decode(blob[m*SIZE//2:(m+1)*SIZE//2],*q.shape),q.cpu(),rtol=0,atol=0)
            out.write(blob)
            def run(u,v): return transform(activation(transform(val)@u.T))@v.T
            ref=activation(val@w1.T)@w2.T
            weights=gv[r,c,None].to(device)
            def energy(t): return (t*weights).square().sum().item()
            stats.append(dict(id=i,cal=len(x),val=len(val),reference=energy(ref),
                              nearest=energy(run(p1[0],p2[0])-ref),adapted=energy(run(a1[0],a2[0])-ref),
                              edits=int((a1[0]!=p1[0]).sum()+(a2[0]!=p2[0]).sum())))
            if i%32==0: print(i,round(time.perf_counter()-start,1),flush=True)
    with tmp.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    report=dict(revision=REV,steps=args.steps,sha256=digest,seconds=time.perf_counter()-start,
                device=torch.cuda.get_device_name(0) if device=='cuda' else device,experts=stats)
    tmp.replace(OUT/(tag+'.bin'))
    dest=ROOT/'results/amd-q2'
    dest.mkdir(exist_ok=True)
    (dest/(tag+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['device'],len(stats),report['seconds'],{k:sum(r[k] for r in stats) for k in stats[0]})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=MODEL)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--rotate',action='store_true')
    p.add_argument('--steps',type=int,default=4)
    build(p.parse_args())
