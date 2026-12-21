"""Build H64 from verified traces one layer at a time, never altering control banks."""
from h64_28 import bank,write_json,torch,safe_open,REV,ExitStack
from scale_capture import config,BATCH,trace_folder,checked_batch
import argparse
from capture28 import MODEL,MOE,ROOT,sha,np
from eval28 import digest
from pathlib import Path
import json


def capture_engine(factor,path,current):
    """Read frozen batches under the exact provenance that produced them."""
    from lab7_data import CAPTURE_PINS
    if factor not in CAPTURE_PINS or sha(path)!=CAPTURE_PINS[factor]:
        return current
    frozen=json.loads(path.read_bytes())['provenance']
    if frozen['weights']!=current['weights'] or frozen['gpu']!=current['gpu']:
        raise ValueError('Frozen calibration model or device changed')
    for key in ('tekken.json','params.json','consolidated.safetensors.index.json'):
        if frozen['files'][key]!=current['files'][key]:
            raise ValueError('Frozen calibration metadata changed')
    return frozen


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('factor',type=int,choices=(4,16,64))
    parser.add_argument('--steps',type=int,choices=(0,4,8,16,32),default=4)
    parser.add_argument('--scales',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--pairs',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--router',action='store_true')
    args=parser.parse_args()
    factor=args.factor
    dest,docs,engine=config(factor)
    engine=capture_engine(factor,dest/'capture.json',engine)
    capture=json.loads((dest/'capture.json').read_bytes())
    folders=[]
    for j in range(0,len(docs),BATCH):
        identity=dict(corpus=digest(docs[j:j+BATCH]),engine=digest(engine))
        folder=trace_folder(identity)
        checked_batch(folder,identity)
        folders.append(folder)
    if capture!=dict(provenance=engine,corpus=digest(docs),sources=sha(dest/'sources.json'),
                     batches=[sha(f/'capture.json') for f in folders]):
        raise ValueError('Capture manifest mismatch')
    index=json.loads((MODEL/'consolidated.safetensors.index.json').read_bytes())['weight_map']
    if set(index.values())!=set(engine['weights']):
        raise ValueError('Unexpected shard list')
    recipe=dict(format='h64-v1',revision=REV,steps=args.steps,capture=sha(dest/'capture.json'),
                quantizer=sha(ROOT/'tools/amd_q2.py'),builder=sha(ROOT/'tools/h64_28.py'),
                scale_builder=sha(Path(__file__)),device=torch.cuda.get_device_name(0),torch=torch.__version__)
    use_p1=args.scales or args.pairs or args.router or args.steps not in (4,16)
    if use_p1:
        from p1 import Search
        from dataclasses import asdict
        search=Search(args.steps,args.scales,args.pairs,args.router)
        recipe['p1']=asdict(search)
        recipe['p1_sources']={p.name:sha(p) for p in ROOT.glob('tools/p1*.py')}
        dest=dest/search.label
        dest.mkdir(exist_ok=True)
    elif args.steps!=4:
        dest=dest/f'steps{args.steps}'
        dest.mkdir(exist_ok=True)
    manifest=dest/'manifest.json'
    if manifest.exists():
        raise FileExistsError('Protected scale model. Use a separate workspace for a different recipe.')
    banks=[]
    with ExitStack() as stack:
        files={p:stack.enter_context(safe_open(MODEL/p,framework='pt',device='cpu')) for p in set(index.values())}
        for i in MOE:
            z=np.empty((len(docs)*384,768),np.float32)
            ids=np.empty((len(z),10),np.int32)
            g=np.empty((len(z),10),np.float32) if use_p1 else None
            for j,folder in enumerate(folders):
                with np.load(folder/f'{i}.npz',allow_pickle=False) as data:
                    sl=slice(j*BATCH*384,(j+1)*BATCH*384)
                    z[sl]=data['z'].reshape(-1,768)
                    ids[sl]=data['ids'].reshape(-1,10)
                    if use_p1:
                        g[sl]=data['g'].reshape(-1,10)
            r=bank(i,torch.from_numpy(z),torch.from_numpy(ids),files,index,recipe,dest,
                   torch.from_numpy(g) if use_p1 else None)
            banks.append({k:v for k,v in r.items() if k not in ('recipe','counts')})
            print(len(banks),i,r['seconds'],r['uncalibrated'],flush=True)
    write_json(manifest,dict(**recipe,banks=banks,positions=len(docs)*384,shards=engine['weights']))


if __name__=='__main__':
    main()
