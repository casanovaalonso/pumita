"""Prepare disjoint Qwen routing windows using the capture runtime's tokenizer."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np


def grams(ids):
    if ids.shape != (256,):
        raise ValueError("Expected 256 token IDs")
    return {ids[j:j+32].tobytes() for j in range(225)}


def select(old, data, out, model, tokenizer, runtime):
    import pyarrow.parquet as pq

    out.mkdir(parents=True, exist_ok=False)
    pool = out / "pool"
    pool.mkdir()
    original = json.loads((old / "manifest.json").read_bytes())
    if len(original) != 88:
        raise ValueError("Unexpected original split")
    prefixes = set()
    for i, record in enumerate(original):
        raw = (old / f"{i}.txt").read_bytes()
        if sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("Damaged original inputs")
        (pool / f"{i:04}.txt").write_bytes(raw)
        prefixes.add(raw[:1024])
    fields = [("general", "text"), ("math", "text"), ("docs", "whole_func_string"),
              ("docs", "func_documentation_string")]
    candidates = []
    # Spread the new documents across different row groups in each shard.
    for slot, (name, field) in enumerate(fields):
        pf = pq.ParquetFile(data / f"{name}.parquet")
        used = 0
        for g in np.linspace(pf.num_row_groups//4 + slot, pf.num_row_groups-1, 24, dtype=int):
            rows = pf.read_row_group(int(g), columns=[field])[0]
            for i, value in enumerate(rows):
                s = value.as_py()
                if not s or len(s) < 2800:
                    continue
                raw = s[:4500].encode()
                if raw[:1024] in prefixes:
                    continue
                prefixes.add(raw[:1024])
                path = pool / f"{len(original)+len(candidates):04}.txt"
                path.write_bytes(raw)
                candidates.append((slot, path, dict(source=name, domain=field, group=int(g),
                                                       index=i, sha256=sha256(raw).hexdigest())))
                used += 1
                break
        if used < 12:
            raise ValueError(f"Too few long documents for {field}")
    # Resolve llama.dll and ggml from the exact same directory as qwen4_capture.
    exe = Path(shutil.copy2(tokenizer, out))
    env = dict(os.environ, PATH=str(runtime.resolve()) + os.pathsep + os.environ["PATH"])
    binary = out / "ids.bin"
    subprocess.run([exe.resolve(), model.resolve(), pool.resolve(), binary.resolve(), "--tokens"],
                   cwd=runtime, env=env, check=True)
    ids = np.fromfile(binary, "<i4")
    if ids[:4].tolist() != [248320, 256, 128, 127]:
        raise ValueError("Unexpected token header")
    ids = ids[4:].reshape(len(original)+len(candidates), 256)
    known = set()
    for row in ids[:88]:
        known.update(grams(row))
    buckets = [[] for _ in fields]
    for (slot, path, meta), row in zip(candidates, ids[88:], strict=True):
        if len(buckets[slot]) == 12 or not known.isdisjoint(grams(row)):
            continue
        known.update(grams(row))
        buckets[slot].append((path, dict(meta, tokens_sha256=sha256(row).hexdigest())))
    print("Selected", list(map(len, buckets)))
    if any(len(b) != 12 for b in buckets):
        raise ValueError("Not enough disjoint windows")
    manifest = []
    for group in zip(*buckets, strict=True):
        for path, meta in group:
            shutil.copyfile(path, out / f"{len(manifest)}.txt")
            manifest.append(meta)
    (out / "manifest.json").write_bytes(json.dumps(manifest, indent=2).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("old", "data", "out", "model", "tokenizer", "runtime"):
        parser.add_argument("--"+key, type=Path, required=True)
    select(**vars(parser.parse_args()))
