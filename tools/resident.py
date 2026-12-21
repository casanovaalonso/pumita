"""Layer-major calibration using the same Vulkan math as Engine.step."""
import numpy as np
from vk_engine import Engine, BLOCKS, MOE, load_into, expand, STAGING
from capture28 import GPU,MODEL

LENGTH=385
BATCH=18
WORDS=835584
TRACE=768+21


class Resident(Engine):
    def plan(self,model,rtr):
        if rtr or self.mxfp8 or self.capacity!=LENGTH:
            raise ValueError('Original-only capture')
        super().plan(model,rtr)
        self.stream_base=self.records+512*WORDS
        self.trace_base=self.stream_base+BATCH*LENGTH*9216
        self.words=self.trace_base+BATCH*LENGTH*TRACE

    def stage(self,i):
        for start in range(0,512,16):
            cursor=0
            view=self.dev.up
            for expert in range(start,start+16):
                for name in ('w1.weight','w1.weight_scale','w2.weight','w2.weight_scale'):
                    file,offset,size=self.files[f'layers.{i}.experts.{expert}.{name}']
                    load_into(file,offset,view[cursor:cursor+size])
                    cursor+=size
            if cursor!=16*WORDS*4:
                raise ValueError(i)
            self.dev.send(self.records+start*WORDS,cursor)
        self.dev.flush()

    def experts(self,i,p):
        for step,src,dst,rows in ((0,self.latent,self.hidden,4096),(1,self.hidden,self.exout,768)):
            self.run('resident',rows,10,self.records,src,dst,step,WORDS,0,0,self.ids)
            if not step:
                self.run('activate',640,1,self.hidden,self.hidden,40960,0)
        self.finish_experts(p)

    def batch(self,docs):
        if not 1<=len(docs)<=BATCH:
            raise ValueError('Batch size')
        file,offset,_=self.files['tok_embeddings.weight']
        for j,d in enumerate(docs):
            if len(d['tokens'])!=384:
                raise ValueError(d['id'])
            data=self.dev.up
            for pos,t in enumerate([1]+d['tokens']):
                file.seek(offset+t*6144)
                row=expand(file.read(6144))*3
                data[pos*36864:(pos+1)*36864]=row
            self.dev.send(self.stream_base+j*LENGTH*9216,LENGTH*36864)
        self.dev.flush()
        for i,kind,ffn in BLOCKS:
            if i>MOE[-1]:
                break
            if ffn=='E':
                self.stage(i)
            state=self.state[i][0]
            size=(3*16896+24*128*64 if kind=='M' else LENGTH*640)*4
            zeros=bytes(size)
            for j in range(len(docs)):
                self.dev.up[:size]=zeros
                self.dev.send(state,size)
                for pos in range(LENGTH):
                    self.position=pos
                    k=j*LENGTH+pos
                    self.streams=self.stream_base+9216*k
                    self.ids=self.trace_base+TRACE*k
                    self.latent=self.ids+21
                    self.block(i,kind,ffn)
                    if pos%64==63:
                        self.dev.flush()
                self.dev.flush()
            if ffn=='E':
                rows=self.dev.read(self.trace_base,len(docs)*LENGTH*TRACE).reshape(len(docs),LENGTH,TRACE)[:,1:]
                ids=rows[:,:,:10].view('<i4')
                g=rows[:,:,10:20]
                z=rows[:,:,21:]
                if (not np.isfinite(rows[:,:,10:]).all() or (rows[:,:,20]<0).any()
                    or (ids<0).any() or (ids>=512).any() or (np.diff(np.sort(ids),axis=-1)==0).any()
                    or (g<0).any() or not np.allclose(g.sum(-1),3.16,atol=2e-6,rtol=0)
                    or not np.any(z,axis=-1).all()):
                    raise ValueError(f'Invalid capture at {i}')
                yield i,z.copy(),ids.copy(),g.copy()


if __name__=='__main__':
    from capture28 import ENGLISH,documents
    import time
    start=time.monotonic()
    docs=documents(ENGLISH)
    with Resident(MODEL,GPU,LENGTH) as engine:
        refs=[np.load(ENGLISH/(d['id']+'.npz')) for d in docs]
        for j,(i,z,ids,g) in enumerate(engine.batch(docs)):
            for k,arr in [('z',z),('ids',ids),('g',g)]:
                ref=np.stack([r[k][:,j] for r in refs])
                np.testing.assert_array_equal(arr,ref,err_msg=f'{i} {k}')
            print(i,round(time.monotonic()-start,2),flush=True)
