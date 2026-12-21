"""Count original evaluation routes missing from H64 calibration by domain and layer."""
import argparse
import json
from pathlib import Path
import numpy as np
from capture28 import ROOT, OUT, ENGLISH, MOE, sha
from eval28 import digest, read_record, save, verify_record


def coverage(run,directory=OUT):
    meta=json.loads((directory/'manifest.json').read_bytes())
    counts=[]
    for i,bank in zip(MOE,meta['banks'],strict=True):
        info=json.loads((directory/f'layer{i}.json').read_bytes())
        if (info['layer']!=i or bank['layer']!=i or info['sha256']!=bank['sha256']
                or sum(info['counts'])!=10*meta['positions'] or len(info['counts'])!=512):
            raise ValueError(i)
        counts.append(info['counts'])
    counts=np.array(counts)
    result={}
    config=run/'input.json'
    docs=json.loads(config.read_bytes())['docs']
    model=sha(ROOT/'results/domain/model_sha256.json')
    config_hash=sha(config)
    for j,d in enumerate(docs):
        path=run/f'{j}.bin'
        record=read_record(run/'mx'/f'{j}.json')
        verify_record(record,dict(mode='mx',model=model,config=config_hash,document=digest(d)),path,d)
        view=np.memmap(path,mode='r',dtype='<f4',shape=(len(d['tokens']),262144+28*20))
        rows=view[:,262144:].reshape(-1,28,20)
        ids=rows[:,:,:10].astype(int)
        g=rows[:,:,10:].astype(np.float64)
        unseen=counts[np.arange(28)[:,None],ids]==0
        for group in ('all',d['domain']):
            dest=result.setdefault(group,np.zeros((4,28)))
            dest[0]+=unseen.sum((0,2))
            dest[1]+=10*len(rows)
            dest[2]+=(unseen*g).sum((0,2))
            dest[3]+=g.sum((0,2))
    def metrics(v):
        return dict(unseen=int(v[0]),selections=int(v[1]),fraction=float(v[0]/v[1]),
                    coefficient_share=float(v[2]/v[3]))
    return dict(manifest=sha(directory/'manifest.json'),uncalibrated=int((counts==0).sum()),
                domains={k:metrics(v.sum(1)) for k,v in result.items()},
                layers={i:dict(**metrics(v),uncalibrated=int((counts[j]==0).sum()))
                        for j,(i,v) in enumerate(zip(MOE,result['all'].T))})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--english',action='store_true')
    args=parser.parse_args()
    run=args.run
    result=coverage(run,ENGLISH if args.english else OUT)
    save(run/('coverage-english.json' if args.english else 'coverage.json'),result)
    print(result['domains'])
