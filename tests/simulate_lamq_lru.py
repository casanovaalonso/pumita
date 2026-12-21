"""Simulate a byte-bounded global LDLQ LRU on the frozen x4 route traces."""
from collections import OrderedDict
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCALE = ROOT / 'build/scale'
RECORD = 1769472


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def routes():
    capture = SCALE / 'x4/capture.json'
    assert sha(capture) == '386c423351028416d64d30484e1448fbd44996881423864f8ab551d4e7383180'
    pins = json.loads(capture.read_bytes())['batches']
    files = {sha(p):p for p in (SCALE/'traces').glob('*/capture.json')}
    batches = []
    for pin in pins:
        meta = files[pin]
        layers = json.loads(meta.read_bytes())['layers']
        assert len(layers) == 28
        parts = []
        for layer in sorted(layers,key=int):
            path = meta.parent / (layer+'.npz')
            assert sha(path) == layers[layer]
            with np.load(path) as trace:
                ids = trace['ids']
                assert ids.shape == (18,384,10) and ids.min() >= 0 and ids.max() < 512
                parts.append(ids + int(layer)*512)
        batches.append(np.stack(parts,axis=2))
    return np.concatenate(batches)


def simulate(data, mib):
    cache = OrderedDict()
    limit = (mib << 20)//RECORD
    hits = 0
    for doc in data:
        cache.clear()
        for key in doc.ravel().tolist():
            if key in cache:
                hits += 1
                cache.move_to_end(key)
            else:
                if len(cache) == limit:
                    cache.popitem(last=False)
                cache[key] = None
    return dict(mib=mib,slots=limit,hits=hits,requests=data.size,hit_rate=hits/data.size,
                mib_per_token=(data.size-hits)*RECORD/(1<<20)/len(data)/384)


if __name__ == '__main__':
    data = routes()
    rows = [simulate(data,mib) for mib in (512,1024,2048,4096,8192)]
    print(rows)
    (ROOT/'build/audit-lamq-lru.json').write_text(json.dumps(rows,indent=2))
