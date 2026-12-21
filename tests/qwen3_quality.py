"""Paired Qwen3 perplexity comparisons on the README and held-out English text."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'build/qwen3-eval'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def heldout():
    tok = Tokenizer.from_file(str(ROOT/'build/Qwen3-8B/tokenizer.json'))
    ids_path = ROOT/'build/qwen3-calibration/ids.npy'
    if not ids_path.exists():
        ids_path = ROOT/'build/qwen3-calibration-ids.npy'
    train = np.load(ids_path).reshape(-1).tolist()
    def grams(ids):
        return {tuple(ids[i:i+32]) for i in range(len(ids)-31)}
    seen = grams(train)
    texts = []
    for source, field in [('general','text'),('math','text'),('docs','func_documentation_string'),('docs','func_code_string')]:
        file = pq.ParquetFile(ROOT/f'data/english/{source}.parquet')
        chosen = []
        for g in range(file.num_row_groups-1,0,-1):
            for text in file.read_row_group(g,columns=[field]).column(0).to_pylist():
                if not text or len(text)<850:
                    continue
                ids = tok.encode(text[:6000],add_special_tokens=False).ids
                if len(ids)<260 or grams(ids[:260]) & seen:
                    continue
                chosen.append(tok.decode(ids[:258]))
                seen.update(grams(ids[:258]))
                if len(chosen)==4:
                    break
            if len(chosen)==4:
                break
        assert len(chosen)==4
        texts.extend(chosen)
    path = OUT/'heldout.txt'
    data = '\n\n'.join(texts)
    ids = tok.encode(data,add_special_tokens=False).ids
    assert len(ids)>=4096 and not grams(ids)&grams(train)
    path.write_bytes(data.encode('utf8'))
    return path


def evaluate(mode,path,chunks,ub):
    log = OUT/f'{path.stem}-{mode}.log'
    args = [ROOT/'build/amd-fork/bin/llama-perplexity.exe','-m',ROOT/f'build/Qwen3-8B-{mode}.gguf',
            '--device','Vulkan0','-ngl','all','--fit','off','--load-mode','mmap',
            '-ot','token_embd.weight=Vulkan0','-c','256','-b','256','-ub',str(ub),'-t','6',
            '--chunks',str(chunks),'-f',path]
    env = os.environ.copy()
    env.pop('GGML_VK_TRELLIS2_SCALAR',None)
    with log.open('wb') as f:
        subprocess.run(args,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    text = log.read_text(errors='replace')
    assert f'calculating perplexity over {chunks} chunks' in text
    match = re.search(r'Final estimate: PPL = ([\d.]+) \+/- ([\d.]+)',text)
    if not match:
        raise RuntimeError(log)
    print(path.name.removesuffix(".fixture"),mode,match[1],flush=True)
    return dict(ppl=float(match[1]),uncertainty=float(match[2]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--modes',nargs='+',default=['Q8_0','T2','Q2_K','LDLQ'])
    parser.add_argument('--output',type=Path,default=ROOT/'results/trellis-amd/qwen3-quality.json')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    report = {}
    for path,chunks,ub in [(ROOT/'refs/qwen3-ppl/README.md.fixture',4,1),(heldout(),16,256)]:
        results = {}
        for mode in args.modes:
            results[mode] = evaluate(mode,path,chunks,ub)
        report[path.name.removesuffix(".fixture")] = dict(sha256=digest(path),chunks=chunks,ub=ub,results=results)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
