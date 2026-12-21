"""Paired teacher-forced evaluation. Cache original FP32 scores per document."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
from capture28 import ROOT, Engine, MODEL, GPU, MOE, OUT, ENGLISH, CORPUS, sha, documents
from vendor.lamq.tokenizer import Tekken


def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


def validate(docs,calibration):
    def phrases(ids):
        return set(zip(*(ids[j:] for j in range(8))))
    sources={d['source'].strip().casefold() for d in calibration}
    fingerprints={digest(d['tokens']) for d in calibration}
    names={d['id'] for d in calibration}
    seen=set()
    for d in calibration:
        seen.update(phrases(d['tokens']))
    if not docs:
        raise ValueError('Empty evaluation')
    for d in docs:
        if any(not isinstance(d.get(k),str) or not d[k].strip() for k in ('id','domain','source')):
            raise ValueError('Invalid metadata')
        ids=d['tokens']
        if (not isinstance(ids,list) or not 1<=len(ids)<=8192
                or any(type(t)!=int or not 1000<=t<262144 for t in ids)):
            raise ValueError('Expected plain Tekken tokens without special IDs')
        key=digest(ids)
        grams=phrases(ids)
        if (d['id'] in names or key in fingerprints or d['source'].strip().casefold() in sources
                or len(grams & seen)>.05*len(grams)):
            raise ValueError(f'Calibration or duplicate overlap: {d["id"]}')
        names.add(d['id'])
        fingerprints.add(key)
        seen.update(grams)


RECORD_VERSION = 2
ROW_FIELDS = {'nll', 'kl', 'top1', 'top5', 'best', 'seconds', 'overlap', 'l1'}


def seal_record(record, binding):
    payload = dict(record, version=RECORD_VERSION, binding=binding)
    return dict(payload, checksum=digest(payload))


def read_record(path):
    def unique_keys(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError(f'Duplicate key in cached evaluation: {path}')
        return obj

    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def verify_record(record,binding,base,doc):
    if (not isinstance(record, dict)
            or record.keys() != {'version', 'binding', 'id', 'source', 'domain',
                                 'rows', 'layers', 'cache', 'checksum'}
            or type(record['version']) is not int or record['version'] != RECORD_VERSION
            or record['binding'] != binding
            or any(record[k] != doc[k] for k in ('id', 'source', 'domain'))):
        raise ValueError('Cached evaluation mismatch. Re-evaluate in a new run directory.')

    rows, layers = record['rows'], record['layers']
    if not isinstance(rows, list) or not rows or len(rows) != len(doc['tokens']):
        raise ValueError('Invalid cached evaluation rows')
    for row in rows:
        if (not isinstance(row, dict) or row.keys() != ROW_FIELDS
                or not all(map(finite_number, row.values()))
                or type(row['top1']) is not int or row['top1'] not in (0, 1)
                or type(row['best']) is not int or not 0 <= row['best'] < 262144
                or not 0 <= row['top5'] <= 1 or not 0 <= row['overlap'] <= 1
                or row['nll'] < 0 or row['l1'] < 0 or row['seconds'] <= 0):
            raise ValueError('Invalid cached evaluation row')

    if (not isinstance(layers, list) or len(layers) != 2 or any(
            not isinstance(values, list) or len(values) != len(MOE)
            or any(not finite_number(x) or x < 0 for x in values)
            for values in layers) or any(x > 1 for x in layers[0])):
        raise ValueError('Invalid cached evaluation layers')
    if record['checksum'] != digest({k: v for k, v in record.items() if k != 'checksum'}):
        raise ValueError('Cached evaluation checksum mismatch')
    if record['cache'] != sha(base):
        raise ValueError('Cached evaluation binary mismatch')


def dataset():
    documents()  # verify pinned corpus hash
    docs=[]
    for d in json.loads(CORPUS.read_bytes()):
        if d['split']=='val':
            n=240 if d['domain']=='code' else 160
            domain='documentacion' if d['domain']=='general' else d['domain']
            docs.append(dict(id=d['id'],source=d['repo'],domain=domain,tokens=d['tokens'][:n]))
    tok=Tekken(MODEL)
    for d in json.loads((ROOT/'experiments/dev28.json').read_bytes()):
        n=142 if d['domain']=='espanol' else 141
        docs.append(dict(id=d['id'],source=d['id'],domain=d['domain'],tokens=tok.encode(d['text'])[:n]))
    if tok.bos!=1 or sum(len(d['tokens']) for d in docs)!=2048:
        raise ValueError('DEV corpus drift')
    return docs


def logsoft(x):
    a=x.astype(np.float64)
    a-=a.max()
    return a-math.log(np.exp(a).sum())


def top5(x):
    # Select boundary ties in ID order.
    threshold=np.partition(x,-5)[-5]
    high=np.flatnonzero(x>threshold)
    ids=np.concatenate((high,np.flatnonzero(x==threshold)[:5-len(high)]))
    return ids[np.argsort(-x[ids],kind='stable')]


def measure(ref,actual,target):
    p=logsoft(ref)
    q=logsoft(actual)
    left,right=top5(ref),top5(actual)
    return dict(nll=float(-q[target]),kl=float((np.exp(p)*(p-q)).sum()),
                top1=int(left[0]==right[0]),top5=len(set(left)&set(right))/5,
                best=int(right[0]))


def routes(a,b):
    # Last dimension contains the ten IDs followed by their coefficients.
    same=a[:,:10,None]==b[:,None,:10]
    count=same.sum((1,2))
    l1=np.where(same,np.abs(a[:,10:,None]-b[:,None,10:]),0).sum((1,2))
    l1+=(a[:,10:]*(~same.any(2))).sum(1)+(b[:,10:]*(~same.any(1))).sum(1)
    return count/10,l1


def aggregate(rows):
    out={k:float(np.mean([r[k] for r in rows])) for k in ('nll','kl','top1','top5','overlap','l1')}
    seconds=[r['seconds'] for r in rows]
    return dict(**out,tokens=len(rows),ppl=math.exp(out['nll']),
                steps_s=len(rows)/sum(seconds),p95_ms=float(np.percentile(seconds,95)*1000))


def score(engine,doc,base,original):
    tokens=doc['tokens']
    rows=[]
    route_rows=[]
    prefix=base.with_suffix('.part') if original else base
    with prefix.open('wb' if original else 'rb') as stream:
        for token,target in zip([1]+tokens[:-1],tokens):
            seen=[]
            engine.observer=lambda i,ids,g: seen.append((i,ids+g.tolist()))
            start=time.perf_counter()
            logits=engine.step(token)
            elapsed=time.perf_counter()-start
            if tuple(i for i,_ in seen)!=MOE:
                raise ValueError('Missing routes')
            actual=np.array([v for _,v in seen],dtype='<f4')
            if original:
                logits.tofile(stream)
                actual.tofile(stream)
                ref,routes0=logits,actual
            else:
                ref=np.fromfile(stream,'<f4',len(logits))
                routes0=np.fromfile(stream,'<f4',28*20).reshape(28,20)
            overlap,l1=routes(routes0,actual)
            route_rows.append(np.stack((overlap,l1)))
            rows.append(dict(**measure(ref,logits,target),seconds=elapsed,
                             overlap=float(overlap.mean()),l1=float(l1.mean())))
        if not original and stream.read(1):
            raise ValueError('Cache length mismatch')
    if original:
        prefix.replace(base)
    return dict(id=doc['id'],domain=doc['domain'],source=doc['source'],rows=rows,
                layers=np.mean(route_rows,axis=0).tolist(),cache=sha(base))


def check_reset(engine):
    engine.observer=None
    a=engine.step(1)
    engine.step(42)
    engine.reset()
    np.testing.assert_array_equal(a,engine.step(1))
    engine.reset()


def generate(engine,tokenizer,english=False):
    results=[]
    prompts=('The capital of France is','The solar system consists of') if english else (
        'La capital de Francia es','El sistema solar está formado por')
    for prompt in prompts:
        ids=tokenizer.encode(prompt,add_special_tokens=True)
        if len(ids)+32>engine.capacity:
            continue
        engine.reset()
        start=time.perf_counter()
        for j,t in enumerate(ids):
            scores=engine.step(t,head=j==len(ids)-1)
        prefill=time.perf_counter()-start
        steps=[]
        output=[]
        for j in range(33):
            t=int(scores.argmax())
            if t==tokenizer.eos:
                break
            output.append(t)
            if j<32:
                start=time.perf_counter()
                scores=engine.step(t)
                steps.append(time.perf_counter()-start)
        results.append(dict(prompt=prompt,ids=output,prefill=prefill,steps=steps,
                            text=b''.join(tokenizer.chunk(t) for t in output).decode('utf8','replace')))
    return results


def evaluate(mode,docs,run,directory=OUT,english=False):
    original=mode=='mx'
    identity=sha({'mx':ROOT/'results/domain/model_sha256.json','rtr':ROOT/'refs/hf-pinned/manifest.json',
                  'h64':directory/'manifest.json'}[mode])
    tag='h64-'+identity[:16] if mode=='h64' else mode
    config=sha(run/'input.json')
    folder=run/tag
    folder.mkdir(exist_ok=True)
    records=[]
    start=time.perf_counter()
    with Engine(MODEL,GPU,max(2,max(len(d['tokens']) for d in docs)),rtr='all' if mode=='rtr' else False) as engine:
        if mode=='h64':
            engine.use_h64(directory)
        if set(engine.overlay)!=(set() if original else set(MOE)):
            raise ValueError('Layer coverage')
        load=time.perf_counter()-start
        check_reset(engine)
        samples=generate(engine,Tekken(MODEL),english)
        print(mode,samples and samples[0]['text'],flush=True)
        for j,d in enumerate(docs):
            base=run/f'{j}.bin'
            path=folder/f'{j}.json'
            binding=dict(mode=mode,model=identity,config=config,document=digest(d))
            if not original:
                reference=read_record(run/'mx'/path.name)
                verify_record(reference,dict(binding,mode='mx',model=sha(ROOT/'results/domain/model_sha256.json')),base,d)
            if path.exists():
                result=read_record(path)
                verify_record(result,binding,base,d)
            else:
                engine.reset()
                result=seal_record(score(engine,d,base,original),binding)
                verify_record(result,binding,base,d)
                save(path,result)
            records.append(result)
            print(mode,d['id'],aggregate(result['rows']),flush=True)
    metrics=evaluation_metrics(records)
    timings=[t for d in samples for t in d['steps']]
    summary=dict(mode=mode,load_seconds=load,reset_checked=True,
                 samples=samples,decode_tps=len(timings)/sum(timings) if timings else None,
                 **metrics)
    if mode=='h64':
        summary['manifest']=sha(directory/'manifest.json')
    save(run/(tag+'.json'),summary)
    print(mode,metrics['metrics']['all'],flush=True)
    return records


def evaluation_metrics(records):
    groups=sorted({d['domain'] for d in records})
    means={k:aggregate([r for d in records if k==d['domain'] or k=='all' for r in d['rows']])
           for k in ['all']+groups}
    layer_mean=np.average([d['layers'] for d in records],axis=0,weights=[len(d['rows']) for d in records])
    return dict(metrics=means,
                layers={str(i):dict(overlap=float(x),l1=float(y)) for i,(x,y) in zip(MOE,layer_mean.T)},
                documents=[dict(id=d['id'],metrics=aggregate(d['rows'])) for d in records])


def paired(reference,candidate):
    # A repository can supply two fragments. Resample whole sources together.
    by_source={}
    for a,b in zip(reference,candidate,strict=True):
        if a['id']!=b['id'] or a['source']!=b['source']:
            raise ValueError('Unpaired documents')
        row=by_source.setdefault(a['source'],np.zeros(2))
        for x,y in zip(a['rows'],b['rows'],strict=True):
            row += (y['nll']-x['nll'],1)
    data=np.array(list(by_source.values()))
    rng=np.random.default_rng(42)
    sums=np.concatenate([data[rng.integers(len(data),size=(100,len(data)))].sum(1)
                         for _ in range(100)])
    delta=data[:,0].sum()/data[:,1].sum()
    return dict(sources=len(data),delta_nll=float(delta),ppl_ratio=math.exp(delta),
                ratio_ci95=np.exp(np.percentile(sums[:,0]/sums[:,1],[2.5,97.5])).tolist())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--input',type=Path,help='JSON list with id, source, domain, tokens (no BOS)')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--english',action='store_true',help='Compare both H64 calibrations on public English DEV')
    args=parser.parse_args()
    if args.english and not args.input:
        args.input=ENGLISH/'dev.json'
    docs=json.loads(args.input.read_bytes()) if args.input else dataset()
    calibration=[dict(d,source=d['repo']) for d in documents()]
    if args.english:
        calibration+=documents(ENGLISH)
    validate(docs,calibration)
    if args.smoke:
        docs=[dict(d,tokens=d['tokens'][:4]) for d in docs[:2]]
    run=args.run
    run.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__), ROOT/'tools/vk_engine.py',ROOT/'build/Release/nano_vulkan.dll',
           MODEL/'tekken.json',ROOT/'refs/hf-pinned/manifest.json',
           ROOT/'results/domain/model_sha256.json',*sorted((ROOT/'build').glob('*.spv'))]
    stamp=dict(docs=docs,gpu=GPU,english=args.english,files={str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else p.name:sha(p)
                                      for p in paths})
    manifest=run/'input.json'
    if manifest.exists() and json.loads(manifest.read_bytes())!=stamp:
        raise ValueError('Different evaluation or model. Choose a new run directory.')
    for shard,digest in json.loads((ROOT/'results/domain/model_sha256.json').read_bytes()).items():
        if sha(MODEL/shard)!=digest:
            raise ValueError(shard)
    if not manifest.exists():
        save(manifest,stamp)
    mx=evaluate('mx',docs,run,english=args.english)
    rtr=evaluate('rtr',docs,run,english=args.english)
    h64=evaluate('h64',docs,run,english=args.english)
    if args.english:
        mixed=evaluate('h64',docs,run,ENGLISH,True)
        comparison=dict(mixed_over_code=paired(h64,mixed),mixed_over_mx=paired(mx,mixed),
                        mixed_over_rtr=paired(rtr,mixed))
        comparison['domains']={}
        for domain in sorted({d['domain'] for d in docs}):
            comparison['domains'][domain]=paired([d for d in h64 if d['domain']==domain],
                                                 [d for d in mixed if d['domain']==domain])
        save(run/'english-paired.json',comparison)
    save(run/('paired-'+sha(OUT/'manifest.json')[:16]+'.json'),
         dict(h64_over_mx=paired(mx,h64),h64_over_rtr=paired(rtr,h64),rtr_over_mx=paired(mx,rtr)))


if __name__=='__main__':
    main()
