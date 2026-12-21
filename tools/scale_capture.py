"""Layer-major calibration with immutable, content-addressed batches shared across factors."""
import argparse
from collections import Counter
import json
from pathlib import Path
import time
import numpy as np
from capture28 import ROOT,MODEL,MOE,GPU,ENGLISH,sha
from resident import Resident,BATCH,LENGTH
from scale_eval import BASE,PIN,verified_dev
from eval28 import digest,validate,save


def arguments():
    parser=argparse.ArgumentParser()
    parser.add_argument('factor',type=int,choices=(4,16,64))
    return parser.parse_args().factor


def config(factor):
    dest=BASE/f'x{factor}'
    docs=json.loads((dest/'cal.json').read_bytes())
    sources=json.loads((dest/'sources.json').read_bytes())
    dev=verified_dev()
    validate(dev,docs)
    if (digest(docs)!=sources['calibration'] or digest(dev)!=sources['evaluation']
            or sources['tokenizer']!=sha(MODEL/'tekken.json') or len(docs)!=9*factor
            or len(set(d['source'] for d in docs))!=len(docs)
            or len(set(d['id'] for d in docs))!=len(docs)
            or any(len(d['tokens'])!=384 or min(d['tokens'])<1000 or max(d['tokens'])>=262144 for d in docs)):
        raise ValueError('Corpus mismatch')
    prev=ENGLISH if factor==4 else BASE/f'x{factor//4}'
    if docs[:len(docs)//4]!=json.loads((prev/'cal.json').read_bytes()):
        raise ValueError('Not nested')
    for j in range(0,len(docs),9):
        if Counter(d['domain'] for d in docs[j:j+9])!=dict(code=3,docs=2,math=2,general=2):
            raise ValueError('Incorrect proportions')
    paths=[Path(__file__), ROOT/'tools/resident.py',ROOT/'tools/vk_engine.py',
           ROOT/'build/Release/nano_vulkan.dll',MODEL/'tekken.json',MODEL/'params.json',
           MODEL/'consolidated.safetensors.index.json',*sorted((ROOT/'build').glob('*.spv'))]
    shards=json.loads((ROOT/'results/domain/model_sha256.json').read_bytes())
    for shard,h in shards.items():
        if sha(MODEL/shard)!=h:
            raise ValueError(shard)
    provenance=dict(gpu=GPU,files={p.name:sha(p) for p in paths},weights=shards)
    return dest,docs,provenance


def checked_batch(folder,identity):
    stamp=json.loads((folder/'capture.json').read_bytes())
    if stamp['identity']!=identity or set(stamp['layers'])!={str(i) for i in MOE}:
        raise ValueError('Stale capture')
    for i in MOE:
        if sha(folder/f'{i}.npz')!=stamp['layers'][str(i)]:
            raise ValueError(f'Trace hash mismatch {folder} {i}')


def trace_folder(identity):
    return BASE/'traces'/digest(identity)


def main():
    factor=arguments()
    dest,docs,provenance=config(factor)
    start=time.monotonic()
    stamps=[]
    with Resident(MODEL,GPU,LENGTH) as engine:
        for j in range(0,len(docs),BATCH):
            batch=docs[j:j+BATCH]
            identity=dict(corpus=digest(batch),engine=digest(provenance))
            folder=trace_folder(identity)
            folder.mkdir(parents=True,exist_ok=True)
            record=folder/'capture.json'
            if not record.exists():
                layers={}
                for k,(i,z,ids,g) in enumerate(engine.batch(batch)):
                    if j==0:
                        for index,d in enumerate(batch[:9]):
                            ref=ENGLISH/(d['id']+'.npz')
                            with np.load(ref) as data:
                                for key,array in [('z',z),('ids',ids),('g',g)]:
                                    np.testing.assert_array_equal(array[index],data[key][:,k])
                    path=folder/f'{i}.npz'
                    np.savez(path,z=z,ids=ids,g=g)
                    layers[str(i)]=sha(path)
                    print(j//BATCH+1,i,round(time.monotonic()-start,1),flush=True)
                save(record,dict(identity=identity,layers=layers))
            checked_batch(folder,identity)
            stamps.append(sha(record))
    path=dest/'capture.json'
    result=dict(batches=stamps,provenance=provenance,sources=sha(dest/'sources.json'),corpus=digest(docs))
    if path.exists() and json.loads(path.read_bytes())!=result:
        raise ValueError('Different capture in destination')
    save(path,result)


if __name__=='__main__':
    main()
