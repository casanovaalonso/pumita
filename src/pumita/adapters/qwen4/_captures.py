"""Shared, CPU-only validation of the original BF16 teacher captures."""

import json
from hashlib import sha256

import numpy as np

from ._shards import EXPERTS, REVISION, WIDTH, _unique

FIT_SHA256 = "72baeb4249e7df55d75b34ff83b7a588194a5cecc0431ae67e2e2217a621f90b"
TOKENS, TOP_K = 262144, 8


def bf16(x):
    return (x.astype("<u4") << 16).view("<f4")


def require_fields(record, expected):
    if not isinstance(record, dict):
        raise ValueError("Expected a JSON object")
    for key, value in expected.items():
        if type(record.get(key)) is not type(value) or record[key] != value:
            raise ValueError(f"Missing or mismatched {key}")


def read_capture(folder, inv, layer, *, tokens=TOKENS, width=WIDTH, experts=EXPERTS, top_k=TOP_K):
    stem = folder / f"layer-{layer:02}"
    record = json.loads(stem.with_suffix(".json").read_bytes(), object_pairs_hook=_unique)
    meta = dict(
        layer=layer, tokens=tokens, revision=REVISION, index_sha256=inv["index_sha256"], fit_sha256=FIT_SHA256
    )
    require_fields(record, meta)

    def read(suffix, width, key):
        path = stem.with_suffix(suffix)
        if path.stat().st_size != tokens * width * 2:
            raise ValueError(f"Wrong capture size for {path}")
        data = np.memmap(path, mode="r", dtype="<u2", shape=(tokens, width))
        meta[key] = sha256(data).hexdigest()
        require_fields(record, {key: meta[key]})
        return data

    ids = read(".ids", top_k, "ids_sha256")
    if ids.max() >= experts:
        raise ValueError("Expert ID out of range")
    if (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("Teacher routes contain duplicate IDs")
    x = read(".bf16", width, "inputs_sha256")
    for i in range(0, tokens, 4096):
        if ((x[i : i + 4096] & 0x7F80) == 0x7F80).any():
            raise ValueError("Nonfinite BF16 activations")
    return x, ids, meta


def routed_rows(ids, *, experts=EXPERTS, top_k=TOP_K):
    """Keep token order within each expert, including empty expert groups."""
    counts = np.bincount(ids.ravel(), minlength=experts)
    rows = np.argsort(ids, axis=None, kind="stable") // top_k
    return np.split(rows, counts.cumsum()[:-1])
