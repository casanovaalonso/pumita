"""Create English-only calibration and DEV sets from pinned public Parquet rows."""
import ast
import textwrap
import hashlib
import json
from urllib.parse import urlsplit
import pyarrow.parquet as pq
import langid
from capture28 import ENGLISH,MODEL,CORPUS,sha
from english_sources import DATA,SOURCES
from vendor.lamq.tokenizer import Tekken

# Zero-based row ordinals in pinned files. No generated text or translations.
ROWS={
    'code':([164,1836,3205],[2716,3574,249,1593]),
    'docs':([44,13337],[13984,8153,16026,11478]),
    'math':([6367,23081],[2690,6497,10273,6045]),
    'general':([2724,2863],[56,2503,2817,2939])
}


def grams(ids):
    return set(zip(*(ids[j:] for j in range(8))))


def main():
    ENGLISH.mkdir(parents=True,exist_ok=True)
    tok=Tekken(MODEL)
    seen=set()
    prior=json.loads(CORPUS.read_bytes())
    repos={d['repo'].lower() for d in prior}
    for d in prior:
        seen.update(grams(d['tokens']))
    used=set()
    sets={'cal':[],'dev':[]}
    metadata=[]
    files={}
    for domain,(train,test) in ROWS.items():
        key='docs' if domain=='code' else domain
        file=DATA/(key+'.parquet')
        if key not in files:
            url,digest=SOURCES[key]
            if sha(file)!=digest:
                raise ValueError(file)
            files[key]=dict(url='https://huggingface.co/datasets/'+url,sha256=digest,bytes=file.stat().st_size)
        field={'code':'func_code_string','docs':'func_documentation_string'}.get(domain,'text')
        columns=[field,'repository_name','func_code_url'] if key=='docs' else [field,'url']
        if key=='general':
            columns=[field,'metadata.url']
        rows=next(pq.ParquetFile(file).iter_batches(max(train+test)+1,columns=columns)).to_pylist()
        for split,n,indices in [('cal',384,train),('dev',128,test)]:
            for i in indices:
                row=rows[i]
                url=row['metadata']['url'] if key=='general' else row.get('url') or row['func_code_url']
                source=(row.get('repository_name') or urlsplit(url).hostname.removeprefix('www.')).lower()
                text=row[field]
                raw_digest=hashlib.sha256(text.encode()).hexdigest()
                if domain=='code':
                    text=textwrap.dedent(text)
                    function=ast.parse(text).body[0]
                    if not ast.get_docstring(function):
                        raise ValueError('Missing Python docstring')
                    doc=function.body[0]
                    lines=text.splitlines(keepends=True)
                    text=''.join(lines[:doc.lineno-1]+lines[doc.end_lineno:])
                    ast.parse(text)
                tokens=tok.encode(text)[:n]
                sample=b''.join(tok.chunk(t) for t in tokens).decode('utf8','ignore')
                lang=langid.classify(sample)[0]
                if lang!='en' or len(tokens)!=n or source in repos or source in used:
                    raise ValueError((domain,i,lang,len(tokens),source))
                g=grams(tokens)
                # Repeated syntax is common in Python. Reject long shared passages.
                if len(g&seen)>0.05*len(g):
                    raise ValueError((domain,i,'overlap',len(g&seen)))
                seen.update(g)
                used.add(source)
                name=f'{domain}-{i}'
                sets[split].append(dict(id=name,source=source,domain=domain,tokens=tokens))
                metadata.append(dict(id=name,domain=domain,split=split,file=key,row=i,field=field,
                                     url=url,source=source,language=lang,tokens=n,
                                     raw_sha256=raw_digest,sha256=hashlib.sha256(text.encode()).hexdigest()))
                print(split,name,source,n,lang)
    for k,target in [('cal',3456),('dev',2048)]:
        if sum(len(d['tokens']) for d in sets[k])!=target:
            raise ValueError(k)
    for k,data in {**sets,'sources':dict(files=files,rows=metadata,tokenizer=sha(MODEL/'tekken.json'))}.items():
        path=ENGLISH/(k+'.json')
        body=json.dumps(data,indent=2,allow_nan=False).encode()
        if path.exists() and path.read_bytes()!=body:
            raise ValueError(f'Preserve previous {path} before changing datasets')
        path.write_bytes(body)


if __name__=='__main__':
    main()
