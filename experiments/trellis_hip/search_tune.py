"""Isolated Windows HIP search replay on real Ember weights, with unit diagonal."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

import numpy as np
from ember_multi import load
from hip_encoder import check
from hip_resident import SEARCH_CONFIGS as CONFIGS
from qwen3_trellis import levels

BASE = "lds-256"
KEYS = ("first", "last")
PTR, UINT = ct.c_void_p, ct.c_uint


def validate_equal(reference, actual):
    if reference != actual:
        raise ValueError(f"Search control mismatch: {reference} vs {actual}")


def verify_control(reference, candidate):
    validate_equal(reference["table"], candidate["table"])
    validate_equal(set(reference["cases"]), set(candidate["cases"]))
    for key, case in candidate["cases"].items():
        for field in ("weights", "shape", "trial_packed"):
            validate_equal(reference["cases"][key][field], case[field])


def choose(layers):
    """Require a 3% reduction on every tuning layer. Keep the default on noise."""
    if not layers or any(set(row) != set(CONFIGS) for row in layers):
        raise ValueError("Incomplete search sweep")
    ratios = {}
    for key in CONFIGS:
        times = []
        for row in layers:
            if not row[key] or not all(isfinite(x) and x > 0 for x in row[key]):
                raise ValueError("Invalid HIP time")
            times.append(median(row[key]) / median(row[BASE]))
        if max(times) <= 0.97:
            ratios[key] = median(times)
    return min(ratios, key=ratios.get) if ratios else BASE


def runtime_path(name):
    if name == "sdk":
        return Path(os.environ["HIP_PATH"]) / "bin/amdhip64_6.dll"
    return Path(os.environ["SystemRoot"]) / "System32/amdhip64_6.dll"


def bind(dll):
    lib = ct.CDLL(str(dll.resolve()))
    lib.search_close.argtypes = [PTR]
    lib.search_close.restype = None
    for func, args in [
        (lib.search_open, [PTR, UINT, UINT, UINT, PTR, PTR]),
        (lib.search_attributes, [UINT, UINT, PTR, PTR, ct.c_size_t]),
        (lib.search_run, [PTR, UINT, UINT, PTR, ct.c_size_t, PTR, PTR, ct.c_size_t]),
    ]:
        func.argtypes, func.restype = args, ct.c_char_p
    return lib


def run_case(lib, weights, rounds, reverse, control):
    batch, rows, width = weights.shape
    blocks = weights.size // 64
    paths = np.empty((blocks, 3, 24), dtype="u1")
    packed = np.empty((blocks, 18), dtype="u1")
    table = np.ascontiguousarray(levels(), dtype="f")
    if (weights.dtype != np.float32 or not weights.flags.c_contiguous
            or not np.isfinite(weights).all() or table.shape != (4096,)):
        raise ValueError("Invalid projection or levels")
    handle = PTR()
    check(lib.search_open(ct.byref(handle), rows, width, batch,
                          weights.ctypes.data, table.ctypes.data))
    try:
        def replay(key):
            elapsed = (ct.c_float * 3)()
            paths.fill(255)
            packed.fill(255)
            check(lib.search_run(handle, *CONFIGS[key], elapsed, len(elapsed),
                                 paths.ctypes.data, packed.ctypes.data, blocks))
            return list(elapsed), [sha256(a).hexdigest() for a in (paths, packed)]

        _, reference = replay(BASE)
        keys = [BASE] if control else list(CONFIGS)
        samples = {key: [] for key in keys}
        host = {key: [] for key in keys}
        for key in keys:
            validate_equal(reference, replay(key)[1])
        for i in range(rounds):
            order = keys[i % len(keys):] + keys[:i % len(keys)]
            for key in (order[::-1] if reverse else order):
                elapsed, digest = replay(key)
                validate_equal(reference, digest)
                samples[key].append(elapsed[0])
                host[key].append(elapsed[1:])
        return dict(shape=list(weights.shape), blocks=blocks, weights=sha256(weights).hexdigest(),
                    trial_packed=reference, samples_ms=samples, submit_wait_ms=host)
    finally:
        lib.search_close(handle)


def worker(args):
    path = runtime_path(args.runtime).resolve(strict=True)
    runtime = ct.CDLL(str(path))
    lib = bind(args.dll)
    kernel = ct.windll.kernel32
    kernel.GetModuleHandleW.restype = PTR
    if kernel.GetModuleHandleW(path.name) != runtime._handle:
        raise RuntimeError("Unexpected HIP runtime")
    attr = {}
    arch = ct.create_string_buffer(256)
    for key in ([BASE] if args.control else CONFIGS):
        values = (ct.c_int * 5)()
        check(lib.search_attributes(*CONFIGS[key], values, arch, len(arch)))
        attr[key] = dict(zip(("registers", "shared", "private", "thread_limit", "active_blocks"), values))
    cases = {}
    for layer in (1, 2, 3):
        for key in KEYS:
            weights = load(layer, key)[2]
            cases[f"{layer}-{key}"] = run_case(lib, weights, args.rounds, args.reverse, args.control)
    return dict(runtime=args.runtime, runtime_sha256=sha256(path.read_bytes()).hexdigest(),
                dll=sha256(args.dll.read_bytes()).hexdigest(), device=arch.value.decode(),
                table=sha256(levels()).hexdigest(), attrs=attr, cases=cases)


def sweep(args):
    def child(name, reverse=False, original=False):
        cmd = [sys.executable, "-B", __file__, "--runtime", name, "--dll",
               str(args.original if original else args.dll), "--rounds", str(0 if original else 6)]
        if reverse:
            cmd.append("--reverse")
        if original:
            cmd.append("--control")
        return json.loads(subprocess.check_output(cmd))

    baseline = child("sdk", original=True) if args.original else None
    if args.reference:
        frozen = json.loads(args.reference.read_bytes())["control"]
        if not frozen:
            raise ValueError("Missing frozen control")
        if baseline:
            verify_control(frozen, baseline)
        else:
            baseline = frozen
    runs = []
    for i, runtime in enumerate(("sdk", "system", "system", "sdk")):
        print(f"Search pass {i+1}/4 ({runtime})", file=sys.stderr, flush=True)
        run = child(runtime, reverse=i >= 2)
        ref = baseline or (runs[0] if runs else run)
        verify_control(ref, run)
        if runs:
            for field in ("device", "dll"):
                validate_equal(runs[0][field], run[field])
        runs.append(run)
    selected = {}
    for runtime in ("sdk", "system"):
        pair = [r for r in runs if r["runtime"] == runtime]
        for field in ("runtime_sha256", "attrs", "dll"):
            validate_equal(pair[0][field], pair[1][field])
        summary = {}
        for key in KEYS:
            layers = [{cfg: sum((r["cases"][f"{layer}-{key}"]["samples_ms"][cfg]
                                  for r in pair), []) for cfg in CONFIGS} for layer in (1, 2, 3)]
            winner = choose([r["cases"][f"{layer}-{key}"]["samples_ms"]
                             for r in pair for layer in (1, 2)])
            medians = [{k: median(v) for k, v in layer.items()} for layer in layers]
            summary[key] = dict(selected=winner, layer_medians_ms=medians,
                                check_ratio=medians[2][winner]/medians[2][BASE])
        selected[runtime] = summary
    return dict(scope="rotated weights, unit diagonal, no feedback or factorization",
                control=baseline, runs=runs, summary=selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, required=True)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--reference", type=Path, help="Verify against a frozen control report")
    parser.add_argument("--runtime", choices=("sdk", "system"))
    parser.add_argument("--rounds", type=int, help="Single-runtime worker only")
    parser.add_argument("--reverse", action="store_true", help="Single-runtime worker only")
    parser.add_argument("--control", action="store_true", help="Single-runtime worker only")
    args = parser.parse_args()
    if args.runtime and (args.reference or args.original):
        parser.error("Reference verification requires a full sweep")
    if not args.runtime and (args.control or args.reverse or args.rounds is not None):
        parser.error("Worker options require --runtime")
    if args.rounds is None:
        args.rounds = 6
    if args.rounds < 0 or (args.rounds == 0 and not args.control):
        parser.error("Positive rounds required for timing")
    print(json.dumps(worker(args) if args.runtime else sweep(args), indent=2, allow_nan=False))
