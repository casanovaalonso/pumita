"""Sample instrumented wave lifetimes in the isolated Ember search probe."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np
from ember_multi import load
from hip_encoder import check
from qwen3_trellis import levels
from search_tune import CONFIGS, KEYS, PTR, bind, runtime_path, validate_equal


def overlap(spans, capacity):
    """Sweep half-open [first timestamp, last timestamp) intervals."""
    if (spans.ndim != 2 or spans.shape[1] != 2 or not len(spans) or capacity < 1
            or np.any(spans[:, 0] >= spans[:, 1])):
        raise ValueError("Missing or nonpositive wave interval")
    t, ix = np.unique(spans.ravel(), return_inverse=True)
    starts = np.bincount(ix[::2], minlength=len(t))
    ends = np.bincount(ix[1::2], minlength=len(t))
    live = np.cumsum(starts-ends)[:-1]
    if live.max() > capacity:
        raise ValueError("Overlap exceeds device wave limit")
    dt = np.diff(t).astype(np.float64)
    span = int(t[-1]-t[0])
    mean = float(np.dot(live, dt)/span)
    peak = int(live.max())
    return dict(peak=peak, mean=mean, span_ticks=span, peak_fraction=peak/capacity,
                mean_fraction=mean/capacity, full_fraction=float(dt[live == capacity].sum()/span))


def measure(lib, weights, refs, rounds, *, configs=CONFIGS, trace=True):
    count, rows, width = weights.shape
    for i, ref in enumerate(refs):
        part = weights[32*i:32*(i+1)]
        validate_equal(ref["weights"], sha256(part).hexdigest())
        validate_equal(ref["shape"], list(part.shape))
    if count != len(refs)*32:
        raise ValueError("Expected complete Ember layers")
    blocks = weights.size//64
    paths = np.empty((blocks, 72), dtype="u1")
    packed = np.empty((blocks, 18), dtype="u1")
    spans = np.zeros((width//64, count*rows*3//32, 2), dtype="uint64")
    limits = (ct.c_int * 2)()
    table = levels()
    handle = PTR()
    check(lib.search_open(ct.byref(handle), rows, width, count,
                          weights.ctypes.data, table.ctypes.data))
    try:
        cases = {k: [] for k in configs}
        for step in range(rounds+1):
            order = list(configs)
            pos = step % len(order)
            for key in order[pos:]+order[:pos]:
                times = (ct.c_float * 3)()
                check(lib.search_run(handle, *CONFIGS[key], times, 3,
                                     paths.ctypes.data, packed.ctypes.data, blocks))
                # Trials are slice-major, packed blocks are expert-major.
                for i, ref in enumerate(refs):
                    trial_view = paths.reshape(width//64, len(refs), -1)[:, i]
                    block_view = packed.reshape(len(refs), -1)[i]
                    validate_equal(ref["trial_packed"], [sha256(np.ascontiguousarray(a)).hexdigest()
                                                         for a in (trial_view, block_view)])
                sample = dict(event_ms=times[0])
                if trace:
                    check(lib.read_wave_spans(handle, spans.ctypes.data, spans.size//2, limits))
                    capacity = limits[0]*limits[1]
                    sample["dispatches"] = [overlap(x, capacity) for x in spans]
                if step:
                    cases[key].append(sample)
        result = dict(shape=list(weights.shape), trial_packed=[r["trial_packed"] for r in refs], cases=cases)
        if trace:
            result.update(capacity=capacity, multiprocessors=limits[0], waves_per_mp=limits[1])
        return result
    finally:
        lib.search_close(handle)


def run(args):
    path = runtime_path(args.runtime)
    hip = ct.CDLL(str(path))
    lib = bind(args.dll)
    get_handle = ct.windll.kernel32.GetModuleHandleW
    get_handle.argtypes, get_handle.restype = [ct.c_wchar_p], PTR
    if get_handle(path.name) != hip._handle:
        raise RuntimeError("Unexpected HIP runtime")
    lib.read_wave_spans.argtypes = [PTR, PTR, ct.c_size_t, PTR]
    lib.read_wave_spans.restype = ct.c_char_p
    ref = json.loads(args.reference.read_bytes())["control"]
    validate_equal(ref["table"], sha256(levels()).hexdigest())
    attrs = {}
    arch = ct.create_string_buffer(256)
    for name in CONFIGS:
        values = (ct.c_int * 5)()
        check(lib.search_attributes(*CONFIGS[name], values, arch, len(arch)))
        attrs[name] = dict(zip(("registers", "shared", "private", "thread_limit", "active_blocks"), values))
    entries = {}
    for layer in (1, 2, 3):
        for key in KEYS:
            name = f"{layer}-{key}"
            entries[name] = measure(lib, load(layer, key)[2], [ref["cases"][name]], args.rounds)
    summary = {}
    for cfg in CONFIGS:
        rows = [s for item in entries.values() for case in item["cases"][cfg] for s in case["dispatches"]]
        summary[cfg] = dict(dispatches=len(rows), max_peak=max(s["peak"] for s in rows),
                            median_peak=median(s["peak"] for s in rows),
                            median_mean_fraction=median(s["mean_fraction"] for s in rows),
                            full_dispatches=sum(s["full_fraction"]>0 for s in rows))
    report = dict(device=arch.value.decode(), runtime=args.runtime, runtime_sha256=sha256(path.read_bytes()).hexdigest(),
                  dll=sha256(args.dll.read_bytes()).hexdigest(), attrs=attrs, summary=summary, entries=entries)
    if args.plain:
        plain = bind(args.plain)
        report["plain_dll"] = sha256(args.plain.read_bytes()).hexdigest()
        scale = report["scale"] = {}
        for key in KEYS:
            data = np.concatenate([load(layer, key)[2] for layer in (1, 2, 3)])
            for count in (1, 2, 3):
                refs = [ref["cases"][f"{layer}-{key}"] for layer in range(1, count+1)]
                weights = data[:32*count]
                case = measure(lib, weights, refs, args.rounds, configs=["lds-256"])
                baseline = measure(plain, weights, refs, 2*args.rounds, configs=["lds-256"], trace=False)
                events = [s["event_ms"] for s in baseline["cases"]["lds-256"]]
                dispatches = [d for s in case["cases"]["lds-256"] for d in s["dispatches"]]
                scale[f"{32*count}-{key}"] = dict(plain_ms=events,
                    plain_ms_per_layer=median(events)/count,
                    median_mean_fraction=median(d["mean_fraction"] for d in dispatches),
                    median_full_fraction=median(d["full_fraction"] for d in dispatches),
                    traced=case)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--plain", type=Path, help="Uninstrumented DLL for the 32/64/96-expert comparison")
    parser.add_argument("--runtime", choices=("sdk", "system"), default="sdk")
    parser.add_argument("--reference", type=Path, default=Path("results/trellis-amd/ember-search.json"))
    parser.add_argument("--rounds", type=int, choices=range(1, 7), default=3)
    print(json.dumps(run(parser.parse_args()), allow_nan=False))
