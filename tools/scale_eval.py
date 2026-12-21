"""Fresh reference and paired H64 scaling checks. Never use unbound legacy caches."""
import argparse
import json
from pathlib import Path
from capture28 import ENGLISH, ROOT, GPU, MODEL, sha, documents
from eval28 import validate,evaluate,paired,save,digest,read_record,verify_record
from coverage28 import coverage

RUN=ROOT/'build/scale-dev-v2'
BASE=ROOT/'build/scale'
PIN=ROOT/'results/english'


def verified_dev():
    docs=json.loads((ENGLISH/'dev.json').read_bytes())
    original=json.loads((PIN/'inputs-redacted.json').read_bytes())
    if [dict(id=d['id'],source=d['source'],domain=d['domain'],tokens_sha256=digest(d['tokens']))
            for d in docs]!=original['docs']:
        raise ValueError('DEV changed')
    if sha(ENGLISH/'manifest.json')!=sha(PIN/'manifest.json'):
        raise ValueError('Control changed')
    return docs


def start(docs):
    RUN.mkdir(exist_ok=True)
    paths=[Path(__file__), ROOT/'tools/eval28.py',ROOT/'tools/vk_engine.py',
           ROOT/'build/Release/nano_vulkan.dll',MODEL/'tekken.json',
           ROOT/'results/domain/model_sha256.json',*sorted((ROOT/'build').glob('*.spv'))]
    stamp=dict(docs=docs,gpu=GPU,english=True,files={p.name:sha(p) for p in paths})
    path=RUN/'input.json'
    if path.exists() and json.loads(path.read_bytes())!=stamp:
        raise ValueError('Scale evaluation configuration changed')
    for shard,h in json.loads((ROOT/'results/domain/model_sha256.json').read_bytes()).items():
        if sha(MODEL/shard)!=h:
            raise ValueError(shard)
    if not path.exists():
        save(path,stamp)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('factor',type=int,choices=(1,4,16,64))
    factor=parser.parse_args().factor
    docs=verified_dev()
    directory=ENGLISH if factor==1 else BASE/f'x{factor}'
    cal=json.loads((directory/'cal.json').read_bytes())
    validate(docs,cal)
    start(docs)
    if factor==1:
        evaluate('mx',docs,RUN,english=True)
    current=evaluate('h64',docs,RUN,directory,True)
    save(RUN/f'coverage-{factor}.json',coverage(RUN,directory))
    if factor==1:
        for tag in ('mx','h64-'+sha(directory/'manifest.json')[:16]):
            old=json.loads((PIN/(tag+'.json')).read_bytes())
            new=json.loads((RUN/(tag+'.json')).read_bytes())
            for domain,v in old['metrics'].items():
                for k in ('nll','kl','top1','top5','overlap','l1'):
                    if abs(v[k]-new['metrics'][domain][k])>1e-10:
                        raise ValueError(f'Failed reference replay {tag} {domain} {k}')
        print('Reference replay OK')
        return
    result={}
    for n in sorted({1,factor//4}):
        old_dir=ENGLISH if n==1 else BASE/f'x{n}'
        identity=sha(old_dir/'manifest.json')
        records=[]
        for j,d in enumerate(docs):
            r=read_record(RUN/('h64-'+identity[:16])/f'{j}.json')
            verify_record(r,dict(mode='h64',model=identity,config=sha(RUN/'input.json'),document=digest(d)),
                          RUN/f'{j}.bin',d)
            records.append(r)
        by_domain={k:paired([d for d in records if d['domain']==k],[d for d in current if d['domain']==k])
                   for k in sorted({d['domain'] for d in docs})}
        result[str(n)]=dict(all=paired(records,current),domains=by_domain,baseline=identity)
    save(RUN/f'paired-{factor}.json',result)
    print(result[str(factor//4)]['all'])


if __name__=='__main__':
    main()
