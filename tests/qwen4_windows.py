"""Disjoint text windows for the Qwen4 expert experiment."""
from pathlib import Path
import pyarrow.parquet as pq
import hashlib, json
from tokenizers import Tokenizer
root = Path('build/q4-trace')
root.mkdir(exist_ok=True)
tok = Tokenizer.from_file('build/Qwen4-35B-A3B/tokenizer-compat/tokenizer.json')
records = []
seen = set()
for name,field in [('general','text'),('math','text'),('docs','whole_func_string'),('docs','func_documentation_string')]:
    file=pq.ParquetFile(f'data/english/{name}.parquet')
    chosen=0
    for batch in file.iter_batches(batch_size=128,columns=[field]):
        for text in batch.column(0).to_pylist():
            if not text or len(text)<1300:
                continue
            text=text[:4500]
            ids=tok.encode(text,add_special_tokens=False).ids
            if len(ids)<320: continue
            grams={tuple(ids[i:i+32]) for i in range(225)}
            if grams&seen: continue
            seen.update(grams)
            chosen+=1
            records.append((chosen,name,field,text))
            if chosen==22: break
        if chosen==22: break
    assert chosen==22
manifest=[]
for i,(_,name,field,text) in enumerate(sorted(records,key=lambda r:r[0])):
    (root/f'{i}.txt').write_bytes(text.encode())
    manifest.append(dict(domain=field,source=name,sha256=hashlib.sha256(text.encode()).hexdigest()))
(root/'manifest.json').write_text(json.dumps(manifest,indent=2))
