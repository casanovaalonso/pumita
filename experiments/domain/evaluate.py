"""B5. Evaluate unmodified and substituted records using the same Vulkan session."""
import sys,json,time,math,hashlib
import numpy as np
from .trace import ROOT,OUT,MODEL,documents,save
from .block import record
from .functional import TASKS,grade
sys.path.insert(0,str(ROOT/'tools'))
from vk_engine import Engine
from vendor.lamq.tokenizer import Tekken


class Bank:
    def __init__(self,file,size,overrides):
        if any(len(x)!=size for x in overrides.values()): raise ValueError('record length')
        self.file,self.size,self.overrides=file,size,overrides
        self.ids=[]

    def seek(self,offset):
        i,r=divmod(offset,self.size)
        if r or not 0<=i<512: raise ValueError('record address')
        self.ids.append(i)
        self.index=i
        if i not in self.overrides: self.file.seek(offset)

    def readinto(self,view):
        if len(view)!=self.size: raise ValueError('short record')
        if self.index not in self.overrides: return self.file.readinto(view)
        view[:]=self.overrides[self.index]
        return len(view)


def reset(engine):
    # All per-layer recurrent and attention caches precede the stream scratch.
    pos=min(min(state) for state in engine.state.values())
    while pos<engine.streams:
        n=min(engine.streams-pos,1<<23)
        engine.dev.up[:4*n]=bytes(4*n)
        engine.dev.send(pos,n*4)
        engine.dev.flush()
        pos+=n
    engine.position=0


def loss(engine,d):
    targets=d['tokens'][:24]
    total=0.
    for token,target in zip([1]+targets[:-1],targets):
        x=engine.step(token).astype(np.float64)
        total+=float(np.log(np.exp(x-x.max()).sum())+x.max()-x[target])
    return dict(nll=total/len(targets),tokens=len(targets),repo=d['repo'],lang=d['lang'],domain=d['domain'])


def generate(engine,task,tok):
    prompt=tok.encode(task['prompt'],add_special_tokens=True)
    for i,token in enumerate(prompt):
        x=engine.step(token,head=i==len(prompt)-1)
    ids=[]
    for j in range(20):
        token=int(x.argmax())
        if token==tok.eos: break
        ids.append(token)
        if '\n' in tok.decode(ids) or j==19: break
        x=engine.step(token)
    suffix=tok.decode(ids).split('\n',1)[0].split('\r',1)[0]
    return dict(**grade(task,suffix),completion=suffix,generated_ids=ids)


def main(supplement=False):
    selection=json.loads((OUT/'selection.json').read_bytes())
    assert (OUT/'block_test.json').exists()
    tok=Tekken(MODEL)
    pilots=selection['pilots']
    variants=['R','P','G'] if supplement else selection['methods']
    jobs=[(d['id'],d) for d in documents() if d['split']=='test']+[(t['id'],t) for t in TASKS]
    result=[]
    rng=np.random.default_rng(42)
    with Engine(MODEL,'AMD Radeon RX 9070 XT',512,'all') as e:
        if len(e.overlay)!=28: raise ValueError('missing bank')
        file,words,*meta=e.overlay[5]
        banks={v:Bank(file,words*4,{i:record(i,v,selection['budget'],selection['stage']) for i in pilots}) for v in variants}
        for i in pilots:
            file.seek(i*words*4)
            if banks['R'].overrides[i]!=file.read(words*4): raise ValueError('published record differs')
        if supplement: variants=['P','G']
        a=e.step(1)
        e.step(42)
        reset(e)
        if not np.array_equal(a,e.step(1)): raise ValueError('reset drift')
        for name,d in jobs:
            for v in rng.permutation(variants).tolist():
                reset(e)
                bank=banks[v]
                bank.ids.clear()
                e.overlay[5]=(bank,words,*meta)
                started=time.perf_counter()
                stats=loss(e,d) if 'tokens' in d else generate(e,d,tok)
                elapsed=time.perf_counter()-started
                if len(bank.ids)!=10*e.position: raise AssertionError('layer coverage')
                result.append(dict(id=name,variant=v,steps=e.position,wall=elapsed,
                                   hits=[bank.ids.count(i) for i in pilots],
                                   routes=hashlib.sha256(np.array(bank.ids,dtype='<u4').tobytes()).hexdigest(),**stats))
                save(OUT/('b5_controls.json' if supplement else 'b5.json'),result)
                print(name,v,stats.get('nll',stats.get('reason')),result[-1]['hits'],flush=True)


if __name__=='__main__': main('--controls' in sys.argv)
