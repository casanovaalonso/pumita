"""Download pinned public Parquet shards only. No dataset scripts are executed."""
from concurrent.futures import ThreadPoolExecutor
from time import sleep
import requests
from capture28 import ROOT,sha

DATA=ROOT/'data/english'
SMOL='HuggingFaceTB/smollm-corpus/resolve/3ba9d605774198c5868892d7a8deda78031a781f/'
SOURCES={
    'math':('HuggingFaceTB/finemath/resolve/e92b25a616738fe95dc186b64dfb19f9c8525594/finemath-4plus/train-00000-of-00064.parquet','5d0b26114b4cf309c82a4ba8f6f45857480b27812e23a46b61b45e8bbed61fe5'),
    'docs':('code-search-net/code_search_net/resolve/bd0cf261e357a3eb5c8fba490d23ec1a1cd59555/python/train-00000-of-00001.parquet','ad9e3a4ab10c2c1d8926d2b26ca2bfcc3aadda1477ba29a933391f93806b9fed'),
    'general':(SMOL+'fineweb-edu-dedup/train-00000-of-00234.parquet','220d0c36f13f24046f080dcd9a9339862d6a0e43f214dd430ed20552c265e309')
}


def fetch(key):
    path,digest=SOURCES[key]
    dest=DATA/(key+'.parquet')
    tmp=dest.with_suffix('.part')
    if dest.exists() and sha(dest)==digest:
        return
    for attempt in range(4):
        try:
            n=tmp.stat().st_size if tmp.exists() else 0
            with requests.get('https://huggingface.co/datasets/'+path+'?download=true',
                              headers={'Range':f'bytes={n}-'} if n else {},stream=True,timeout=90) as r:
                if r.status_code==416 and n:
                    tmp.unlink(missing_ok=True)
                r.raise_for_status()
                with tmp.open('ab' if r.status_code==206 else 'wb') as f:
                    for part in r.iter_content(2**20):
                        f.write(part)
            if sha(tmp)!=digest:
                tmp.unlink(missing_ok=True)
                raise ValueError(key)
            tmp.replace(dest)
            print(key,dest.stat().st_size,flush=True)
            return
        except (requests.RequestException,ValueError) as exc:
            print(key,type(exc).__name__,flush=True)
            if attempt==3:
                raise
            sleep(3)


if __name__=='__main__':
    DATA.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,SOURCES))
