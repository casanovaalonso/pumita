"""Pinned expert bank inventory and restartable byte-range downloader."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import hashlib
import json
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = ('https://huggingface.co/shinmegamiboson/Mistral-5-Nano-LookAtMyQuant-32GB/'
       'resolve/77a3aa6bf6e845567c03c86bc7cb4ae9aa500fee/')
BITS = {'rtr2':8,'rtr2p25':9,'rtr2p5':10,'rtr2p75':11,'rtr3':12}
CHUNK = 32 << 20


def inventory():
    raw = (ROOT/'refs/hf-pinned/manifest.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != 'c54136e235b49240c780e9523753edb3a6496d706605adcf9843a4c0c6bd6edf':
        raise ValueError('Unverified manifest')
    manifest = json.loads(raw)
    for layer, spec in manifest['layers'].items():
        i = int(layer)
        bank = ROOT/'data'/(f'l{i}' if i in (5,7) else 'rtr28')/f'experts_layer_{i:02}.bin'
        meta = manifest['files'][bank.name]
        bits = BITS[spec['rate']]
        if spec['record_bytes'] != 2*768*4096*bits//32+9728 or meta['bytes'] != 512*spec['record_bytes']:
            raise ValueError(layer)
        yield i, bank, bits, meta['bytes'], meta['sha256']


def verify(bank, size, digest):
    if bank.stat().st_size != size:
        raise ValueError(f'Bad size for {bank}')
    with bank.open('rb') as f:
        if hashlib.file_digest(f,'sha256').hexdigest() != digest:
            raise ValueError(f'Bad SHA256 for {bank}')


def fetch(task):
    bank, size, start = task
    end = min(start+CHUNK,size)-1
    part = bank.with_suffix(f'.{start}.part')
    if part.exists() and part.stat().st_size == end-start+1:
        return part
    tmp = part.with_suffix('.tmp')
    for attempt in range(8):
        try:
            url = URL+bank.name+f'?download=true&offset={start}&try={attempt}'
            req = urllib.request.Request(url, headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
            with urllib.request.urlopen(req,timeout=100) as response:
                if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{size}':
                    raise ValueError((response.status,response.headers.get('Content-Range')))
                with tmp.open('wb') as out:
                    remaining = end-start+1
                    while remaining:
                        buf = response.read(min(1<<20,remaining))
                        if not buf:
                            raise EOFError('Short range')
                        out.write(buf)
                        remaining -= len(buf)
            tmp.replace(part)
            return part
        except Exception as exc:
            print(f'{bank.name} offset={start} retry={attempt+1} {type(exc).__name__} {str(exc)[:100]}',flush=True)
            if attempt == 7:
                raise
            time.sleep(min(2**attempt,20))


def download(workers):
    started = time.monotonic()
    with ThreadPoolExecutor(workers) as pool:
        jobs = []
        for i,bank,bits,size,digest in inventory():
            if bank.exists():
                verify(bank,size,digest)
                print('verified',i,flush=True)
                continue
            bank.parent.mkdir(exist_ok=True)
            jobs.append((bank,size,digest,[pool.submit(fetch,(bank,size,n)) for n in range(0,size,CHUNK)]))
        for bank,size,digest,futures in jobs:
            parts = [job.result() for job in futures]
            temp = bank.with_suffix('.building')
            with temp.open('wb') as out:
                for part in parts:
                    out.write(part.read_bytes())
            try:
                verify(temp,size,digest)
            except ValueError:
                # The manifest authenticates whole banks, not individual ranges.
                # Discard only the unverified parts for this bank before retrying.
                temp.unlink()
                for part in parts:
                    part.unlink()
                raise
            temp.replace(bank)
            for part in parts:
                part.unlink()
            print('verified',bank.name,round(time.monotonic()-started,1),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=6)
    download(parser.parse_args().workers)
