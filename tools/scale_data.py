"""Nested, exact 3:2:2:2 public English mixtures for H64 scaling."""
import ast
import json
import hashlib
import re
import textwrap
import warnings
from urllib.parse import urlsplit
import pyarrow.parquet as pq
import langid
from english_sources import DATA,SOURCES
from capture28 import ENGLISH,MODEL,CORPUS,sha
from prepare_english import grams
from scale_eval import BASE,PIN,verified_dev
from eval28 import validate,digest
from vendor.lamq.tokenizer import Tekken

COUNTS={'code':3,'docs':2,'math':2,'general':2}


def candidates(domain):
    key='docs' if domain=='code' else domain
    field={'code':'func_code_string','docs':'func_documentation_string'}.get(domain,'text')
    cols=[field,'repository_name','func_code_url'] if key=='docs' else (
        [field,'metadata'] if domain=='general' else [field,'url','score','language_score','language'])
    index=-1
    for batch in pq.ParquetFile(DATA/(key+'.parquet')).iter_batches(1024,columns=cols):
        for row in batch.to_pylist():
            index+=1
            text=row[field]
            if not text or not 1500<=len(text)<=40000 or not text.isascii() and domain in ('code','docs'):
                continue
            if key=='docs':
                source=row['repository_name'].lower()
                url=row['func_code_url']
                if not source or not url or re.search('generated|automatically created',text[:512],re.I):
                    continue
            else:
                meta=row.get('metadata',row)
                url=meta['url']
                host=urlsplit(url).hostname
                if not host or meta['language']!='en' or meta['language_score']<.90:
                    continue
                source=host.lower().removeprefix('www.')
                if meta['score']<(4.25 if domain=='math' else 3.25):
                    continue
                if re.search(r'cookie|log in|sign up|all rights reserved|enable javascript|�|=\s*=|\[link\]',text[:1800],re.I):
                    continue
                if domain=='math' and not re.search(r'\\(frac|sum|sqrt|int|lim|begin|math|left)|\$[^$]{3,80}\$',text[:1200]):
                    continue
            raw=hashlib.sha256(text.encode()).hexdigest()
            if domain=='code':
                try:
                    text=textwrap.dedent(text)
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore')
                        tree=ast.parse(text)
                        fn=tree.body[0]
                        if not isinstance(fn,(ast.FunctionDef,ast.AsyncFunctionDef)) or not ast.get_docstring(fn):
                            continue
                        doc=fn.body[0]
                        lines=text.splitlines(keepends=True)
                        text=''.join(lines[:doc.lineno-1]+lines[doc.end_lineno:])
                        ast.parse(text)
                    if len(text)<1350:
                        continue
                except (ValueError,TypeError,SyntaxError,IndexError,RecursionError):
                    continue
            yield dict(id=f'{domain}-{index}',source=source,url=url,field=field,row=index,file=key,
                       domain=domain,raw_sha256=raw,sha256=hashlib.sha256(text.encode()).hexdigest()),text


def write_once(path,value):
    raw=json.dumps(value,indent=2,allow_nan=False).encode()
    if path.exists():
        if path.read_bytes()!=raw:
            raise ValueError(f'Preserving old {path}')
    else:
        tmp=path.with_suffix('.tmp')
        tmp.write_bytes(raw)
        tmp.replace(path)


def main():
    tok=Tekken(MODEL)
    docs=json.loads((ENGLISH/'cal.json').read_bytes())
    dev=verified_dev()
    sources=json.loads((PIN/'sources.json').read_bytes())
    meta=[d for d in sources['rows'] if d['split']=='cal']
    if (sha(ENGLISH/'sources.json')!=sha(PIN/'sources.json') or len(docs)!=9
            or any(sha(DATA/(k+'.parquet'))!=h for k,(_,h) in SOURCES.items())):
        raise ValueError('Sources changed')
    for d in docs:
        import numpy as np
        path=ENGLISH/(d['id']+'.npz')
        if sha(path)!=json.loads((PIN/'manifest.json').read_bytes())['traces'][d['id']]:
            raise ValueError('Control trace changed')
        with np.load(path) as a:
            if a['tokens'].tolist()!=[1]+d['tokens']:
                raise ValueError(d['id'])
    used={d['source'] for d in docs+dev}
    excluded=set().union(*(grams(d['tokens']) for d in dev))
    seen=set()
    for d in docs+json.loads(CORPUS.read_bytes()):
        seen.update(grams(d['tokens']))
        if 'repo' in d:
            used.add(d['repo'].lower())
    streams={k:candidates(k) for k in COUNTS}
    for group in range(2,65):
        for domain,count in COUNTS.items():
            for record,text in streams[domain]:
                if record['source'] in used:
                    continue
                ids=tok.encode(text)[:384]
                if len(ids)!=384 or min(ids)<tok.offset or len(set(ids))<75:
                    continue
                g=grams(ids)
                if g&excluded or len(g&seen)>.05*len(g):
                    continue
                sample=b''.join(tok.chunk(t) for t in ids).decode('utf8','ignore')
                if langid.classify(sample)[0]!='en':
                    continue
                used.add(record['source'])
                seen.update(g)
                docs.append(dict(id=record['id'],source=record['source'],domain=domain,tokens=ids))
                meta.append(dict(**record,language='en',tokens=384,split='cal'))
                count-=1
                if not count:
                    break
            if count:
                raise ValueError(f'Insufficient {domain} sources for group {group}')
        if group in (4,16,64):
            validate(dev,docs)
            dest=BASE/f'x{group}'
            dest.mkdir(exist_ok=True,parents=True)
            write_once(dest/'cal.json',docs)
            write_once(dest/'sources.json',dict(files=sources['files'],rows=meta,calibration=digest(docs),
                                                  evaluation=digest(dev),tokenizer=sha(MODEL/'tekken.json')))
            print(group,len(docs),digest(docs),flush=True)


if __name__=='__main__':
    main()
