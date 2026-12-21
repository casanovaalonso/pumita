"""Split tokenized English shards by connected URL/repository/text components."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

COUNTS = {"general": 812684, "docs": 412178, "math": 104680}
FIELDS = {"general": "text", "docs": "whole_func_string", "math": "text"}
SOURCES = {
    "general": "220d0c36f13f24046f080dcd9a9339862d6a0e43f214dd430ed20552c265e309",
    "docs": "ad9e3a4ab10c2c1d8926d2b26ca2bfcc3aadda1477ba29a933391f93806b9fed",
    "math": "5d0b26114b4cf309c82a4ba8f6f45857480b27812e23a46b61b45e8bbed61fe5",
}
TOKENIZER = "d3b4df07a0ce3940b15c77e2ea17ab5627ca0c4bf982d2eb37966aea0a81c918"


def file_hash(path):
    with path.open("rb") as stream:
        return __import__("hashlib").file_digest(stream, "sha256").hexdigest()


def partition(groups, hashes, *, components=False):
    """Return one uint8 label per row, merging both kinds of equality transitively."""
    if len(groups) != len(hashes):
        raise ValueError("Group/hash length mismatch")
    n = len(groups)
    parent = list(range(n))
    size = [1] * n

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]

    for values in (groups, hashes):
        first = {}
        for i, value in enumerate(values):
            key = bytes(value)
            if len(key) != 32:
                raise ValueError("Expected SHA-256 values")
            previous = first.setdefault(key, i)
            union(i, previous)
        del first
    minima = {}
    for i, value in enumerate(hashes):
        root = find(i)
        key = bytes(value)
        if root not in minima or key < minima[root]:
            minima[root] = key
    if components:
        return np.array([minima[find(i)] for i in range(n)], dtype="V32")
    return np.fromiter((int.from_bytes(minima[find(i)][:8], "big") % 100 == 0
                        for i in range(n)), dtype=np.uint8, count=n)


def build(root, out):
    root, out = Path(root), Path(out)
    if out.exists():
        raise FileExistsError(out)
    markers = sorted(root.glob("*.json"))
    if not markers or {p.stem for p in markers} != {p.stem for p in root.glob("*.npz")}:
        raise ValueError("Missing or orphan shard")
    groups, hashes, sizes, lengths, shards = [], [], [], [], []
    offsets = dict.fromkeys(COUNTS, 0)
    indices = dict.fromkeys(COUNTS, 0)
    for marker in markers:
        match = re.fullmatch(r"(general|docs|math)-(\d{4})", marker.stem)
        if not match:
            raise ValueError(f"Unexpected shard {marker.name}")
        domain, index = match.group(1), int(match.group(2))
        meta = json.loads(marker.read_bytes())
        path = marker.with_suffix(".npz")
        if (index != indices[domain] or meta["offset"] != offsets[domain]
                or meta["source"] != SOURCES[domain] or meta["tokenizer"] != TOKENIZER
                or meta["field"] != FIELDS[domain] or file_hash(path) != meta["sha256"]):
            raise ValueError(f"Invalid shard {marker.name}")
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {"ids", "lengths", "groups", "hashes", "sizes"}:
                raise ValueError("Unexpected shard arrays")
            lens, byte_sizes = data["lengths"], data["sizes"]
            g, h = data["groups"], data["hashes"]
            ids = data["ids"]
            n = meta["rows"]
            if (lens.shape != (n,) or byte_sizes.shape != (n,)
                    or g.shape != (n,) or h.shape != (n,)
                    or lens.dtype != np.dtype("<i8") or byte_sizes.dtype != np.dtype("<i8")
                    or g.dtype != np.dtype("V32") or h.dtype != np.dtype("V32")
                    or ids.dtype != np.dtype("<u2") or ids.ndim != 1
                    or (lens < 0).any() or (byte_sizes < 0).any()
                    or int(lens.sum()) != ids.size or ids.size != meta["tokens"]
                    or int(byte_sizes.sum()) != meta["utf8"]):
                raise ValueError(f"Invalid arrays {marker.name}")
            groups.extend(g.tolist())
            hashes.extend(h.tolist())
            sizes.append(byte_sizes)
            lengths.append(lens)
        shards.append((marker.stem, domain, n))
        offsets[domain] += n
        indices[domain] += 1
    if offsets != COUNTS:
        raise ValueError(f"Incomplete source coverage: {offsets}")
    labels = partition(groups, hashes)
    del groups, hashes
    result, totals = {}, {d: {s: dict(rows=0, bytes=0, tokens=0)
                            for s in ("fit", "dev")} for d in COUNTS}
    pos = 0
    for (stem, domain, n), byte_sizes, lens in zip(shards, sizes, lengths, strict=True):
        label = labels[pos:pos+n].copy()
        result[stem] = label
        for value, split in enumerate(("fit", "dev")):
            mask = label == value
            entry = totals[domain][split]
            entry["rows"] += int(mask.sum())
            entry["bytes"] += int(byte_sizes[mask].sum())
            entry["tokens"] += int(lens[mask].sum())
        pos += n
    with out.open("xb") as stream:
        np.savez(stream, **result)
    print(json.dumps(dict(totals=totals, sha256=file_hash(out)), sort_keys=True), flush=True)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.root, args.out)


if __name__ == "__main__":
    main()
