"""Tokenize the entire local English corpus with Granite, without truncation."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np


def chunks(values, width):
    for start in range(0, len(values), width):
        yield values[start:start+width]


def process(root, tokenizer_path, dest):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
    from english_sources import SOURCES, sha
    pin = sha(tokenizer_path)
    if pin != "d3b4df07a0ce3940b15c77e2ea17ab5627ca0c4bf982d2eb37966aea0a81c918":
        raise ValueError("Wrong tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("math", "docs", "general"):
        file = root/(name+".parquet")
        if sha(file) != SOURCES[name][1]:
            raise ValueError(file)
        data = pq.ParquetFile(file)
        field = "whole_func_string" if name == "docs" else "text"
        group = {"docs":"repository_name","general":"metadata.url","math":"url"}[name]
        total = 0
        stamp = time.monotonic()
        for i, batch in enumerate(data.iter_batches(2048, columns=[field, group])):
            out = dest/f"{name}-{i:04d}.npz"
            marker = out.with_suffix(".json")
            meta = dict(source=SOURCES[name][1], tokenizer=pin, field=field, offset=total, rows=len(batch))
            total += len(batch)
            if marker.exists():
                old = json.loads(marker.read_bytes())
                if any(old[k]!=v for k,v in meta.items()) or old["sha256"] != sha(out):
                    raise ValueError(marker)
                continue
            texts = batch[field].to_pylist()
            if any(not isinstance(s,str) for s in texts):
                raise ValueError("Missing text")
            origins = batch["metadata" if name=="general" else group].to_pylist()
            if name=="general":
                origins = [row["url"] for row in origins]
            groups = [sha256((s or "").strip().lower().encode()).digest() for s in origins]
            hashes = [sha256(s.encode()).digest() for s in texts]
            tokens, lengths = [], []
            for part in chunks(texts, 128):
                enc = tokenizer.encode_batch_fast(part, add_special_tokens=False)
                for e in enc:
                    ids = e.ids
                    tokens.extend(ids)
                    lengths.append(len(ids))
            if len(lengths)!=len(texts) or (tokens and max(tokens)>=49152):
                raise ValueError("Incomplete tokenization")
            tmp = out.with_suffix(".tmp")
            with tmp.open("wb") as stream:
                np.savez(stream, ids=np.asarray(tokens,dtype="<u2"), lengths=np.array(lengths,"<i8"),
                         groups=np.array(groups,"V32"), hashes=np.array(hashes,"V32"),
                         sizes=np.array([len(t.encode()) for t in texts],"<i8"))
            tmp.replace(out)
            meta.update(tokens=len(tokens), utf8=sum(len(s.encode()) for s in texts), sha256=sha(out))
            tmp = marker.with_suffix(".pending")
            tmp.write_text(json.dumps(meta,sort_keys=True),encoding="utf-8")
            tmp.replace(marker)
            if i%10==0 or total==data.metadata.num_rows:
                print(name,total,data.metadata.num_rows,round(time.monotonic()-stamp,1),flush=True)
        if total != data.metadata.num_rows:
            raise ValueError(name)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path("data/english"))
    parser.add_argument("--tokenizer",type=Path,default=Path("build/granite-3.1-1b-a400m-base/tokenizer.json"))
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    process(args.root,args.tokenizer,args.out)
