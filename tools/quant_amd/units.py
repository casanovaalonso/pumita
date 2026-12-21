"""Freeze the M04 calibration mask before generating any candidates."""

from dataclasses import asdict
import hashlib
import heapq
import json
from pathlib import Path
import re

import numpy as np

from .model import PROJS, ffn_key
from .sensitivity import Block, Unit

LAYERS = (0, 1, 3, 18, 33)
COUNT = 32
WIDTH = 4096
INTERMEDIATE = 12288


def _traces(traces, *, pilot=False):
    if set(traces) != set(PROJS):
        raise ValueError("Expected gate, up and down traces")
    if any(np.asarray(traces[p]).dtype.kind not in "iuf" for p in PROJS):
        raise ValueError("Expected real numeric traces")
    arrays = tuple(np.asarray_chkfinite(traces[p], dtype="<f8") for p in PROJS)
    if any(a.ndim != 2 or not a.size or np.any(a < 0) for a in arrays):
        raise ValueError("Expected nonnegative block traces")
    gate, up, down = arrays
    n, m = len(gate), len(down)
    if (gate.shape != up.shape or gate.shape[1]*64 != m or down.shape[1]*64 != n
            or (pilot and (n, m) != (INTERMEDIATE, WIDTH))):
        raise ValueError("Wrong block trace dimensions")
    return arrays


def select_layer(layer, traces, *, count=COUNT):
    """Greedy disjoint triples, equivalent to sorting by (-trace, i, j, o)."""
    if type(layer) is not int or layer not in LAYERS:
        raise ValueError("Layer outside the pilot")
    gate, up, down = _traces(traces)
    if type(count) is not int or not 1 <= count <= gate.size:
        raise ValueError("Invalid unit count")
    groups = down.shape[1]
    cols = gate.shape[1]
    with np.errstate(over="raise"):
        left = (gate + up).reshape(64, groups, cols).transpose(1, 0, 2).copy().reshape(groups, -1)
    right = down.T.copy()
    heap = []

    def push(r):
        # Within one residue the two sides form a complete bipartite graph.
        # Addition may round distinct scores to a tie. Find the first *pair*
        # attaining the rounded maximum, not merely each side's first maximum.
        a, b = left[r], right[r]
        largest = b.max()
        with np.errstate(over="raise"):
            scores = a + largest
            k = int(scores.argmax())
            if scores[k] == -np.inf:
                return
            o = int((a[k] + b).argmax())
        q, j = divmod(k, cols)
        heapq.heappush(heap, (-scores[k], q * groups + r, j, o))

    for r in range(groups):
        push(r)
    units = []
    for _ in range(count):
        _, i, j, o = heapq.heappop(heap)
        q, r = divmod(i, groups)
        block = Block(i, j)
        units.append(Unit(layer, block, block, Block(o, r)))
        left[r, q * cols + j] = right[r, o] = -np.inf
        push(r)
    return tuple(units)


def select_units(traces_by_layer, promoted):
    """Exclude any layer containing a fixed Q4_0 FFN matrix. Never backfill."""
    names = {ffn_key(i, p): i for i in range(36) for p in PROJS}
    promoted = set(promoted)
    if promoted - names.keys():
        raise ValueError("Unknown promoted matrix")
    excluded = {names[k] for k in promoted}
    required = set(LAYERS) - excluded
    if (any(type(i) is not int or i not in LAYERS for i in traces_by_layer)
            or not required.issubset(traces_by_layer)):
        raise ValueError("Missing or unexpected pilot traces")
    units = []
    for layer in LAYERS:
        if layer in required:
            _traces(traces_by_layer[layer], pilot=True)
            units.extend(select_layer(layer, traces_by_layer[layer]))
    return tuple(units)


def traces_sha256(traces_by_layer):
    """Hash the five fixed-size trace triples in layer and projection order."""
    if any(type(i) is not int for i in traces_by_layer) or set(traces_by_layer) != set(LAYERS):
        raise ValueError("Expected all pilot layers")
    digest = hashlib.sha256()
    for layer in LAYERS:
        for array in _traces(traces_by_layer[layer], pilot=True):
            digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


def _manifest(units, fit_sha256, n, seed, traces_sha256):
    if (type(n) is not int or n <= 0 or type(seed) is not int or seed < 0
            or any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h)
                   for h in (fit_sha256, traces_sha256))):
        raise ValueError("Invalid calibration provenance")
    if len(units) != COUNT * len(LAYERS):
        raise ValueError("Incomplete pilot mask")
    used = set()
    for index, u in enumerate(units):
        if (type(u.layer) is not int or u.layer != LAYERS[index // COUNT]
                or u.gate != u.up or u.down.block != u.gate.row % (INTERMEDIATE // 64)):
            raise ValueError("Misaligned unit")
        for p in PROJS:
            b = getattr(u, p)
            rows, cols = (WIDTH, INTERMEDIATE) if p == "down" else (INTERMEDIATE, WIDTH)
            key = (u.layer, p, b)
            if (type(b.row) is not int or type(b.block) is not int or not 0 <= b.row < rows
                    or not 0 <= b.block < cols // 64 or key in used):
                raise ValueError("Invalid or overlapping pilot block")
            used.add(key)
    calibration = dict(fit_sha256=fit_sha256, n=n, seed=seed, traces_sha256=traces_sha256)
    data = dict(schema="m04-h64-v1", calibration=calibration, units=[asdict(u) for u in units])
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def freeze_units(path, units, *, fit_sha256, n, seed, traces_sha256):
    """Write the canonical mask once and return its eligible_units_sha256."""
    payload = _manifest(units, fit_sha256, n, seed, traces_sha256)
    with Path(path).open("xb") as f:
        f.write(payload)
    return hashlib.sha256(payload).hexdigest()


def load_units(path, digest):
    payload = Path(path).read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Mask digest mismatch")
    data = json.loads(payload)
    units = tuple(Unit(u["layer"], *(Block(**u[p]) for p in PROJS)) for u in data["units"])
    if _manifest(units, **data["calibration"]) != payload:
        raise ValueError("Noncanonical mask")
    return units
