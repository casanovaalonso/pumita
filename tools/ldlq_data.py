"""Independent English confirmation split plus pinned public functional tasks."""
from collections import Counter
import gzip
import json
import random

import langid
import requests

from capture28 import MODEL, ROOT, CORPUS, sha
from eval28 import digest, validate, Tekken
from english_sources import DATA, SOURCES
from prepare_english import grams
from scale_data import candidates, write_once
from scale_eval import verified_dev

RUN = ROOT/'results/runs/ldlq4096-x4-v1'
BENCH = {
    'HumanEval.jsonl.gz': ('human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz',
                           'b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef'),
    'test.jsonl': ('grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl',
                   '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14')
}


def tasks(tok):
    for name,(url,pin) in BENCH.items():
        path = RUN/name
        if not path.exists():
            r = requests.get('https://raw.githubusercontent.com/openai/'+url, timeout=60)
            r.raise_for_status()
            path.write_bytes(r.content)
        if sha(path) != pin:
            raise ValueError(name)
    with gzip.open(RUN/'HumanEval.jsonl.gz','rt',encoding='utf8') as stream:
        human = [json.loads(line) for line in stream]
    gsm = [json.loads(line) for line in (RUN/'test.jsonl').read_bytes().splitlines()]
    if {r['task_id'] for r in human} != {f'HumanEval/{i}' for i in range(164)} or len(human)!=164 or len(gsm)!=1319:
        raise ValueError('Benchmark version mismatch')
    rows = []
    for r in human:
        prompt = ('Complete this Python function. Return only the full Python code including the signature '
                  'and required imports in a single python code block. Do not include tests.\n\n'+r['prompt'])
        rows.append(dict(id=r['task_id'].replace('/','-'), tokens=tok.chat(prompt), limit=512, case=r))
    for i in sorted(random.Random(20261220).sample(range(len(gsm)),200)):
        r = gsm[i]
        prompt = ('Solve the math problem briefly. End with a line containing #### followed by the numeric '
                  'answer only.\n\n'+r['question'])
        rows.append(dict(id=f'GSM8K-{i}', tokens=tok.chat(prompt), limit=512, case=r))
    if any(len(r['tokens'])+r['limit']>8192 or r['tokens'][0]!=1 for r in rows):
        raise ValueError('Task context')
    return rows


def corpus(tok):
    for k,(_,pin) in SOURCES.items():
        if sha(DATA/(k+'.parquet')) != pin:
            raise ValueError(k)
    old = json.loads(CORPUS.read_bytes())
    denied = verified_dev() + json.loads((ROOT/'build/scale/x64/cal.json').read_bytes())
    denied += [dict(d,source=d['repo']) for d in old]
    used = {d['source'].strip().casefold() for d in denied}
    used.update(r['repo'].strip().casefold() for r in json.loads((ROOT/'results/domain/sources.json').read_bytes()))
    seen = set().union(*(grams(d['tokens']) for d in denied))
    docs,meta = [],[]
    for domain in ('code','docs','math','general'):
        sizes = Counter({2048:2,512:14,412:3})
        for row,text in candidates(domain):
            if row['source'].strip().casefold() in used:
                continue
            ids = tok.encode(text)[:2048]
            n = next((k for k in sizes if sizes[k] and len(ids)>=k),None)
            if not n:
                continue
            ids = ids[:n]
            g = grams(ids)
            if min(ids)<tok.offset or len(set(ids))<75 or len(g & seen)>.05*len(g):
                continue
            if langid.classify(tok.decode(ids))[0]!='en':
                continue
            used.add(row['source'].strip().casefold())
            seen.update(g)
            docs.append(dict(id=row['id'],source=row['source'],domain=domain,tokens=ids))
            meta.append(dict(row,n=n,token_hash=digest(ids)))
            sizes[n]-=1
            if not any(sizes.values()):
                break
        if any(sizes.values()):
            raise ValueError((domain,sizes))
        print('Frozen',domain,len(docs),flush=True)
    validate(docs,denied)
    if sum(len(d['tokens']) for d in docs)!=50000:
        raise ValueError('Length')
    return docs,meta


if __name__ == '__main__':
    RUN.mkdir(exist_ok=True,parents=True)
    tokenizer = Tekken(MODEL)
    task_rows = tasks(tokenizer)
    write_once(RUN/'tasks.json',task_rows)
    docs,meta = corpus(tokenizer)
    write_once(RUN/'confirmation.json',docs)
    write_once(RUN/'data.json',dict(files=SOURCES,benchmarks=BENCH,rows=meta,tokenizer=sha(MODEL/'tekken.json'),
                                    dev=digest(verified_dev()),tasks=digest(task_rows),corpus=digest(docs),
                                    bos=1,eos=False,positions=50000,seed=20261220))
    print('Data',sha(RUN/'data.json'))
