"""Independent exhaustive check of every proposed mutation on sample real rows."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from experiments.domain.trace import Model,codecs,BUILD,OUT,save
from experiments.domain.search import directions,boundaries,MASKS,parts
from experiments.domain.moments import pilots


def main():
    report={}
    with Model() as model:
        for i in pilots():
            w1=model.mx(i,1,'cpu')
            for m in (1,2):
                vectors=directions(i,w1,m,False)
                w=w1 if m==1 else model.mx(i,m,'cpu')
                q,s=parts(model.record(i))[2*m-2:2*m]
                for row in (0,len(q)-1):
                    raw=q[row].view(torch.uint8).numpy().tobytes()
                    number=int.from_bytes(raw,'little')
                    candidates=[raw]+[(number^(mask<<(c-4))).to_bytes(len(raw),'little')
                                       for c in boundaries(w.shape[1],False)[:16] for mask in MASKS.tolist()]
                    b=torch.frombuffer(bytearray(b''.join(candidates)),dtype=torch.int32).reshape(len(candidates),-1)
                    idx=codecs.unpack_periodic_trellis_u32(b,w.shape[1],(2,))
                    error=codecs.rotate(w[row:row+1]).double()-model.table[idx].double()*s[row].double()
                    for method,v in vectors.items():
                        scores=(error if v is None else error@v.T).square().sum(1)
                        winner=int(scores.argmin())
                        blob=(BUILD/'weights'/str(i)/f'w{m}_16_0'/(method+'.bin')).read_bytes()
                        got=parts(blob)[2*m-2][row].numpy().tobytes()
                        if got!=candidates[winner]: raise AssertionError((i,m,row,method,winner))
                        report[f'{i}/{m}/{row}/{method}']=winner
    save(OUT/'exhaustive.json',report)
    print(len(report),'winners verified against all 577 candidates')


if __name__=='__main__': main()
