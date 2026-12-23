"""Time transfers of the 128 MiB gate/up moment buffer on Windows HIP."""
import argparse
from contextlib import ExitStack
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter as clock

import numpy as np


def check(code):
    if code:
        raise RuntimeError(f"HIP status {code}")


def summary(samples, payload):
    ms = median(samples)
    rate = payload/ms/1e6
    return dict(ms=samples, median_ms=ms, payload_GB_s=rate, effective_GB_s=2*rate)


def time_batch(hip, pairs, size, mode, start, end):
    elapsed = ct.c_float()
    before = clock()
    check(hip.hipEventRecord(start, None))
    for dst, src in pairs:
        if mode == "sync":
            check(hip.hipMemcpy(dst, src, size, 3))
            check(hip.hipDeviceSynchronize())
        else:
            check(hip.hipMemcpyAsync(dst, src, size, 3, None))
    check(hip.hipEventRecord(end, None))
    check(hip.hipEventSynchronize(end))
    wall = (clock()-before)*1000
    check(hip.hipEventElapsedTime(ct.byref(elapsed), start, end))
    return wall, elapsed.value


def sweep(hip, raw, rounds=12):
    """Compare eight disjoint D2D copies on the default stream per sample."""
    data = raw.view(np.uint8)
    size, copies = data.nbytes, 8
    payload = size*copies
    modes = ("sync", "grouped")
    samples = {mode: [] for mode in modes}
    report = dict(bytes_per_copy=size, copies=copies, payload_bytes=payload,
                  sha256=sha256(data).hexdigest(), source="first bytes XOR slot index",
                  warmup_pairs=1, order=[], verified_bytes_per_batch=payload,
                  effective_bytes="payload read + payload written")
    with ExitStack() as stack:
        src, dst, start, end = (ct.c_void_p() for _ in range(4))
        for buf in (src, dst):
            check(hip.hipMalloc(ct.byref(buf), payload))
            stack.callback(hip.hipFree, buf)
        for event in (start, end):
            check(hip.hipEventCreate(ct.byref(event)))
            stack.callback(hip.hipEventDestroy, event)
        pairs = [(dst.value+i*size, src.value+i*size) for i in range(copies)]
        expected, out = np.empty_like(data), np.empty_like(data)
        for i, (_, address) in enumerate(pairs):
            np.bitwise_xor(data, i, out=expected)
            check(hip.hipMemcpy(address, expected.ctypes.data, size, 1))

        for r in range(-1, rounds):
            order = modes if r < 0 or r % 2 == 0 else modes[::-1]
            if r >= 0:
                report["order"].append(order)
            for mode in order:
                # Poison every byte before each trial to catch stale results.
                np.bitwise_not(data, out=expected)
                for address, _ in pairs:
                    check(hip.hipMemcpy(address, expected.ctypes.data, size, 1))
                timing = time_batch(hip, pairs, size, mode, start, end)
                for i, (address, _) in enumerate(pairs):
                    check(hip.hipMemcpy(out.ctypes.data, address, size, 2))
                    np.bitwise_xor(data, i, out=expected)
                    if not np.array_equal(out, expected):
                        raise ValueError(f"{mode} round {r} mismatch at slot {i}")
                if r >= 0:
                    samples[mode].append(timing)
    for mode in modes:
        wall, event = zip(*samples[mode])
        report[mode] = dict(wall=summary(list(wall), payload), event=summary(list(event), payload))
    return report


def run(grouped=False):
    with np.load("build/trellis-hip/ember1-deterministic.npz") as data:
        raw = data["first"]
    hip = ct.CDLL(str(Path(os.environ["HIP_PATH"])/"bin/amdhip64_6.dll"))
    ptr = ct.c_void_p
    hip.hipMalloc.argtypes = [ct.POINTER(ptr), ct.c_size_t]
    hip.hipFree.argtypes = [ptr]
    hip.hipMemcpy.argtypes = [ptr, ptr, ct.c_size_t, ct.c_int]
    hip.hipDeviceSynchronize.argtypes = []
    if grouped:
        if raw.nbytes != 128*1024**2:
            raise ValueError("Expected 128 MiB of gate/up moments")
        hip.hipMemcpyAsync.argtypes = [*hip.hipMemcpy.argtypes, ptr]
        hip.hipEventCreate.argtypes = [ct.POINTER(ptr)]
        hip.hipEventDestroy.argtypes = [ptr]
        hip.hipEventRecord.argtypes = [ptr, ptr]
        hip.hipEventSynchronize.argtypes = [ptr]
        hip.hipEventElapsedTime.argtypes = [ct.POINTER(ct.c_float), ptr, ptr]
        return sweep(hip, raw)
    a, b = ptr(), ptr()
    report = dict(bytes=raw.nbytes, sha256=sha256(raw).hexdigest())
    try:
        for buf in (a, b):
            check(hip.hipMalloc(ct.byref(buf), raw.nbytes))
        for name, dst, src, kind in (("host", a, raw.ctypes.data, 1), ("device", b, a, 3)):
            samples = []
            for _ in range(13):
                start = clock()
                check(hip.hipMemcpy(dst, src, raw.nbytes, kind))
                check(hip.hipDeviceSynchronize())
                samples.append((clock()-start)*1000)
            report[name] = dict(ms=samples[1:], payload_GB_s=raw.nbytes/median(samples[1:])/1e6)
        out = np.empty_like(raw)
        check(hip.hipMemcpy(out.ctypes.data, b, raw.nbytes, 2))
        np.testing.assert_array_equal(raw, out)
    finally:
        for buf in (a, b):
            if buf:
                hip.hipFree(buf)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", action="store_true",
                        help="compare per-copy waits with grouped 8 x 128 MiB D2D copies")
    print(json.dumps(run(parser.parse_args().sweep), indent=2, allow_nan=False))
