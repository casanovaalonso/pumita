"""Tokenize separate Ember fit/dev windows from the pinned grouped corpus."""
import argparse
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from scripts.granite_split import SOURCES, FIELDS, file_hash

SPLIT = Path("build/granite-split-21.npz")
TOKENIZER = Path("build/ember-2b/tokenizer.json")


def windows():
    if file_hash(SPLIT) != "816d5e644c5158581cbb570696fcf68e615f9b06cc6e0d068ce70757107252e7":
        raise ValueError("Invalid grouped partition")
    if file_hash(TOKENIZER) != "c3622d1829a9e355349d27915a274718b55a5f997e0bb6009c6a472b51ff2eff":
        raise ValueError("Wrong Ember tokenizer")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    rng = np.random.default_rng(20261222)
    pools = [[], []]
    with np.load(SPLIT) as labels:
        for domain in sorted(SOURCES):
            path = Path("data/english") / (domain + ".parquet")
            if file_hash(path) != SOURCES[domain]:
                raise ValueError(path)
            batches = pq.ParquetFile(path).iter_batches(2048, columns=[FIELDS[domain]])
            for i, batch in enumerate(batches):
                parts = labels[f"{domain}-{i:04d}"]
                if len(parts) != len(batch):
                    raise ValueError("Partition mismatch")
                for label, pool in enumerate(pools):
                    selected = rng.permutation(np.flatnonzero(parts == label))[:96 if not label else 8]
                    text = [batch.column(0)[int(j)].as_py()[:4096] for j in selected]
                    rows = []
                    for item in tokenizer.encode_batch(text):
                        if len(item.ids) >= 128:
                            pos = int(rng.integers(len(item.ids) - 127))
                            rows.append(tuple(item.ids[pos:pos+128]))
                    pool.append(rows)
            print("Tokenized", domain, flush=True)
    used = set()
    for pool, size in zip(pools, (16384, 512), strict=True):
        order = rng.permutation(len(pool))
        out = []
        for depth in range(max(map(len, pool))):
            for i in order:
                if len(pool[i]) > depth and pool[i][depth] not in used:
                    used.add(pool[i][depth])
                    out.append(pool[i][depth])
            if len(out) >= size:
                break
        if len(out) < size:
            raise ValueError("Insufficient full windows")
        yield np.asarray(out[:size], dtype="<i8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    fit, dev = windows()
    with args.dest.open("xb") as f:
        np.savez(f, fit=fit, dev=dev)
    print(fit.shape, dev.shape, file_hash(args.dest))
