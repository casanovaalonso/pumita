"""Layer-local reference, event profiling and same-shape Ember replay."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from time import perf_counter as clock

import numpy as np
from hip_resident import hashes, resident
from qwen3_trellis import levels

ROOT = Path("build/trellis-hip")
HISTORY = Path("build/ember-2b/ldlq01/fit.json")
STAGES = ("sums", "rotations", "damp", "panel", "solve", "update",
          "factor_pack", "weights", "feedback", "search", "commit")


def load(block, key):
    meta = json.loads(HISTORY.read_bytes())
    with np.load(ROOT/f"ember{block}-deterministic.npz") as data:
        if (data["block"] != block or data["revision"] != meta["weights"]
                or data["fit"] != meta["fit"]
                or data["historical"] != meta["files"][f"stats{block-1}.npz"]):
            raise ValueError("Invalid Ember capture provenance")
        counts = data["counts"]
        np.testing.assert_array_equal(counts, meta["counts"][block-1])
        weights = (np.concatenate([data["gate"], data["up"]], axis=2)
                   if key == "first" else data["down"])
        return data[key], counts, np.ascontiguousarray(weights.swapaxes(1,2))


def identity(values):
    return [sha256(a).hexdigest() for a in values]


def profile(bank, reference):
    lib = bank.lib
    lib.trace_start.restype = lib.trace_read.restype = ct.c_char_p
    lib.trace_read.argtypes = [ct.c_void_p, ct.c_void_p]
    samples = []
    with bank.schedule(32) as replay:
        if hashes(*replay(True)) != reference:
            raise ValueError("Instrumented replay mismatch")
        for _ in range(8):
            times = np.zeros(12, dtype="f")
            attrs = np.zeros((4, 6), dtype="i")
            error = lib.trace_start()
            if error:
                raise RuntimeError(error)
            output = replay()
            error = lib.trace_read(times.ctypes.data, attrs.ctypes.data)
            if error or sha256(output).hexdigest() != reference[0]:
                raise RuntimeError(error or "Trace altered packed output")
            samples.append(times[1:].tolist())
    return dict(columns=STAGES, timings_ms=samples,
                median_ms=dict(zip(STAGES, map(median, zip(*samples)))),
                attr_columns=["threads", "registers", "shared_bytes", "private_bytes",
                              "active_blocks_limit", "threads_limit"],
                attrs=dict(zip(("update","feedback","search","commit"), attrs.tolist())))


def references(dll, trace):
    table = levels()
    old = json.loads(Path("results/trellis-amd/ember-moments.json").read_bytes())
    report = dict(dll=sha256(dll.read_bytes()).hexdigest(), trace=sha256(trace.read_bytes()).hexdigest())
    for block in (1, 2, 3):
        record = {}
        with np.load(ROOT/f"ember{block}-deterministic.npz") as data:
            record.update(stats=data["stats_hash"].item(), historical=data["historical"].item())
        for key in ("first", "last"):
            values = load(block, key)
            with resident(dll, *values, table) as bank, bank.schedule(32) as replay:
                reference = hashes(*replay(True))
            if block == 1 and reference != (old[key]["packed_sha256"], old[key]["lower_sha256"]):
                raise ValueError("Block 1 baseline changed")
            with resident(trace, *values, table) as bank:
                record[key] = dict(inputs=identity(values), reference=reference,
                                   profile=profile(bank, reference))
        report[str(block)] = record
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, default=ROOT/"pipeline/trellis_tiled.dll")
    parser.add_argument("--trace", type=Path, default=ROOT/"trace/trellis_tiled.dll")
    print(json.dumps(references(**vars(parser.parse_args())), indent=2, allow_nan=False))
