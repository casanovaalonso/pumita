"""Original Vulkan calibration. Independent sessions per document, no BOS samples."""
import hashlib
import argparse
import json
from pathlib import Path
import numpy as np
from vk_engine import ROOT, Engine, MOE

MODEL = Path.home()/'Documents/models/NemoChonk-Nano-95B-A7B-Preview'
GPU = 'AMD Radeon RX 9070 XT'
OUT = ROOT/'build/h64'
ENGLISH = ROOT/'build/h64-english'
CORPUS = ROOT/'build/domain/corpus.json'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def destination():
    parser=argparse.ArgumentParser()
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--english',action='store_true')
    group.add_argument('--scale',type=int,choices=(4,16,64))
    args=parser.parse_args()
    if args.scale:
        return ROOT/'build/scale'/f'x{args.scale}'
    return ENGLISH if args.english else OUT


def documents(directory=OUT):
    if directory not in (OUT,ENGLISH):
        raise ValueError('Use scale_capture.py for scale experiments')
    if directory==ENGLISH:
        return json.loads((directory/'cal.json').read_bytes())
    if sha(CORPUS) != json.loads((ROOT/'results/domain/b1.json').read_bytes())['corpus_sha256']:
        raise ValueError('Corpus mismatch')
    return [d for d in json.loads(CORPUS.read_bytes()) if d['split']=='cal' and d['domain']=='code']


def capture_identity(docs):
    shards=json.loads((ROOT/'results/domain/model_sha256.json').read_bytes())
    if any(sha(MODEL/k)!=v for k,v in shards.items()):
        raise ValueError('Checkpoint mismatch')
    paths=[Path(__file__), ROOT/'tools/vk_engine.py',MODEL/'tekken.json',
           ROOT/'build/Release/nano_vulkan.dll',*sorted((ROOT/'build').glob('*.spv'))]
    return dict(corpus=hashlib.sha256(json.dumps(docs,sort_keys=True).encode()).hexdigest(),
                files={p.name:sha(p) for p in paths},weights=shards,gpu=GPU)


def verify_trace(path,identity):
    record=json.loads(path.with_suffix('.trace.json').read_bytes())
    if record!=dict(identity=identity,id=path.stem,sha256=sha(path)):
        raise ValueError(f'Trace provenance mismatch: {path}')


def capture(doc,directory=OUT):
    tokens = [1]+doc['tokens']
    rows = []
    with Engine(MODEL,GPU,len(tokens)) as engine:
        def observe(i,ids,g):
            if engine.position:
                rows.append((i,engine.dev.read(engine.latent,768),ids,g))
        engine.observer = observe
        for j,t in enumerate(tokens):
            engine.step(t,head=False)
            if j%64==0:
                print(doc['id'],j,flush=True)
    layers,z,ids,g = zip(*rows)
    if layers != MOE*len(doc['tokens']) or not np.isfinite(z).all():
        raise ValueError('Invalid calibration')
    path = directory/(doc['id']+'.npz')
    tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f:
        np.savez(f,tokens=tokens,layers=MOE,z=np.array(z).reshape(-1,28,768),
                 ids=np.array(ids,dtype=np.int32).reshape(-1,28,10),g=np.array(g).reshape(-1,28,10))
    tmp.replace(path)


if __name__=='__main__':
    directory=destination()
    if (directory/'manifest.json').exists():
        raise FileExistsError('Protected H64 control. Use a new capture directory.')
    directory.mkdir(exist_ok=True,parents=True)
    docs=documents(directory)
    identity=capture_identity(docs)
    for doc in docs:
        path=directory/(doc['id']+'.npz')
        if path.parent!=directory or path.name!=doc['id']+'.npz':
            raise ValueError('Unsafe document id')
        if path.exists():
            verify_trace(path,identity)
            with np.load(path,allow_pickle=False) as data:
                if data['tokens'].tolist()!=[1]+doc['tokens']:
                    raise ValueError('Calibration changed. Preserve old traces separately.')
        else:
            capture(doc,directory)
            path.with_suffix('.trace.json').write_text(json.dumps(dict(identity=identity,id=path.stem,sha256=sha(path))))
