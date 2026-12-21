"""Capture untuned FP32 first MoE inputs. Each batch row starts at BOS."""
import sys, os, json, hashlib, tempfile
from pathlib import Path
from contextlib import ExitStack
from dataclasses import replace
import torch
from safetensors import safe_open

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'build/domain'
OUT=ROOT/'results/domain'
MODEL=Path.home()/'Documents/models/NemoChonk-Nano-95B-A7B-Preview'
LAMQ=Path(os.environ.get('LAMQ_AUDIT',Path(tempfile.gettempdir())/'lamq-audit'))
sys.path.insert(0,str(LAMQ))
from runtime_cuda.mistral5 import arch, codecs
REV='8b1fcd46eae2d962c3ccdab0d1dc929990ac2a07'
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
torch.set_num_threads(5)
P='layers.5.'
BUILD.mkdir(exist_ok=True,parents=True)
OUT.mkdir(exist_ok=True,parents=True)


def save(path,data):
    path.write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf8')


def check(z,ids,g):
    if (z.ndim!=2 or z.shape[1]!=768 or ids.shape!=(len(z),10) or g.shape!=ids.shape or
        ids.dtype not in (torch.int32,torch.int64) or not z.isfinite().all() or not g.isfinite().all()
        or (g<0).any() or (ids<0).any() or (ids>=512).any() or (ids.sort().values.diff()==0).any()
        or not torch.allclose(g.sum(-1),torch.full_like(g[:,0],3.16),atol=2e-6,rtol=0)):
        raise ValueError('Invalid expert trace')


class Model(ExitStack):
    def __init__(self):
        super().__init__()
        self.index=json.loads((MODEL/'consolidated.safetensors.index.json').read_bytes())['weight_map']
        self.files={p:self.enter_context(safe_open(MODEL/p,framework='pt',device='cpu')) for p in set(self.index.values())}
        self.bank=None
        self._table=None
    @property
    def table(self):
        if self._table is None:
            self._table=torch.load(ROOT/'refs/hf-pinned/codebooks.pt',weights_only=True,map_location='cpu')['rtr2'].float()
        return self._table
    def __getitem__(self,k):
        return self.files[self.index[k]].get_tensor(k)
    def mx(self,i,m,device=DEVICE):
        k=f'{P}experts.{i}.w{m}.weight'
        w=self[k].to(device)
        s=self[k+'_scale'].to(device)
        # E8M0 powers by exact exponent construction. Reject the reserved NaN code.
        if (s==255).any(): raise ValueError(k)
        scales=torch.where(s==0,0x00400000,s.int()<<23).view(torch.float32)
        lut=torch.tensor(arch.FP4,device=device)
        return (lut[torch.stack((w&15,w>>4),-1).long().reshape(*s.shape,32)]*scales[...,None]).flatten(-2)
    def record(self,i):
        if self.bank is None:
            self.bank=self.enter_context((ROOT/'data/l5/experts_layer_05.bin').open('rb'))
        n=codecs.expert_bytes(768,4096,'rtr2')
        self.bank.seek(i*n)
        return self.bank.read(n)


def documents():
    return json.loads((BUILD/'corpus.json').read_bytes())


def load(split,domain=None):
    rows=[]
    for d in documents():
        if d['split']!=split or (domain and d['domain']!=domain): continue
        v=torch.load(BUILD/(d['id']+'.pt'),weights_only=True,map_location='cpu')
        if any(v[k]!=d[k] for k in ('id','split','domain','repo','lang')) or v['revision']!=REV or v['tokens']!=[1]+d['tokens']:
            raise ValueError('Mixed trace partitions or sources')
        check(v['z'],v['ids'],v['g'])
        rows.append(v)
    return rows


@torch.inference_mode()
def capture(model,docs):
    cfg=replace(arch.Mistral5NanoConfig.from_params_json(MODEL/'params.json'),mx_activations=False)
    dense={k:model[k].float().to(DEVICE) for k in model.index if k.startswith(tuple(f'layers.{i}.' for i in range(6))) and '.experts.' not in k}
    seen={}
    class Done(Exception): pass
    class Tap(arch.Weights):
        def read(self,streams,p,branch):
            val=super().read(streams,p,branch)
            if p==P and branch=='ffn':
                seen['shared']=val
                raise Done
            return val
        def linear(self,x,name):
            val=super().linear(x,name)
            if name==P+'routed_expert_down_proj': seen['z']=val
            return val
    w=Tap(dense,cfg,mxfp8=False)
    def route(p,ids,g):
        seen.update(ids=ids,g=g)
    w.on_route=route
    blocks=[arch.DecoderBlock(w,*block) for block in cfg.blocks if block[0]<=5]
    emb=model['tok_embeddings.weight']
    def run(ids):
        seen.clear()
        x=emb[ids].to(DEVICE,dtype=torch.float32)
        state=arch.ModelState()
        streams=x.unsqueeze(-2).repeat(1,1,3,1)
        ix=None
        try:
            for block in blocks:
                streams,ix=block(streams,state,ix)
        except Done: pass
        if set(seen)!={'shared','ids','g','z'}: raise RuntimeError(seen.keys())
        return {k:x.cpu() for k,x in seen.items()}
    probe=torch.tensor([[1]+docs[0]['tokens'][:15]])
    a=run(probe)
    probe[:,8:]=123
    b=run(probe)
    for k in a: torch.testing.assert_close(a[k][:,:8],b[k][:,:8],atol=0,rtol=0)
    for n in range(0,len(docs),3):
        batch=docs[n:n+3]
        values=run(torch.tensor([[1]+d['tokens'] for d in batch]))
        for j,d in enumerate(batch):
            v={k:t[j,1:].clone() for k,t in values.items()}
            check(v['z'],v['ids'],v['g'])
            torch.save(dict(**v,**{k:d[k] for k in ('id','repo','lang','split','domain')},tokens=[1]+d['tokens'],
                            revision=REV,layer=5,precision='FP32',position=torch.arange(1,len(d['tokens'])+1)),BUILD/(d['id']+'.pt'))
        print(n+len(batch),DEVICE,flush=True)


def main():
    docs=documents()
    if len({d['id'] for d in docs})!=len(docs) or any(len(d['tokens'])!=384 for d in docs): raise ValueError('Document IDs/length')
    for repo in {d['repo'] for d in docs}:
        if len({d['split'] for d in docs if d['repo']==repo})!=1: raise ValueError('Repository leakage')
    with Model() as model:
        for name in model.files:
            if (MODEL/'.cache/huggingface/download'/(name+'.metadata')).read_text().splitlines()[0]!=REV: raise ValueError(name)
        for i in (0,42):
            for m in (1,2):
                k=f'{P}experts.{i}.w{m}.weight'
                torch.testing.assert_close(model.mx(i,m).cpu(),arch.dequant_mxfp4(model[k],model[k+'_scale']),atol=0,rtol=0)
        capture(model,docs)
    counts={}
    for domain in ('code','general'):
        counts[domain]=torch.bincount(torch.cat([v['ids'] for v in load('cal',domain)]).flatten(),minlength=512).tolist()
    order=sorted(range(512),key=lambda i:(-min(c[i] for c in counts.values()),i))
    save(OUT/'b1.json',dict(revision=REV,device=DEVICE,pilots=order[:3],cal=counts,corpus_sha256=hashlib.sha256((BUILD/'corpus.json').read_bytes()).hexdigest()))
    print(order[:3],[(counts['code'][i],counts['general'][i]) for i in order[:3]])

if __name__=='__main__': main()
