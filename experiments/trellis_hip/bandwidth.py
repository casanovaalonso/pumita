"""Compare coalesced HIP kernels with hipMemcpyAsync on disjoint D2D copies."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from math import isfinite
import os
from pathlib import Path
from random import Random
from statistics import median


CONFIGS = {"hipMemcpyAsync": (0, 0, 0)}
for threads in (128, 256, 512):
    for width, unroll in ((4, 1), (16, 1), (16, 4), (16, 8)):
        CONFIGS[f"t{threads}-b{width}-u{unroll}"] = (threads, width, unroll)


class Trial(ct.Structure):
    _fields_ = [("threads", ct.c_uint), ("width", ct.c_uint), ("unroll", ct.c_uint),
                ("active_blocks", ct.c_int), ("registers", ct.c_int),
                ("event_ms", ct.c_float), ("wall_ms", ct.c_float)]


class Device(ct.Structure):
    _fields_ = [("name", ct.c_char * 256), ("index", ct.c_int), ("runtime", ct.c_int),
                ("units", ct.c_int), ("warp", ct.c_int), ("max_threads", ct.c_int),
                ("l2", ct.c_int)]


def summary(ms, payload):
    if not ms or not all(isfinite(x) and x > 0 for x in ms):
        raise ValueError("Invalid copy times")
    center = median(ms)
    return dict(ms=ms, median_ms=center, mad_ms=median(abs(x - center) for x in ms),
                payload_GB_s=payload / center / 1e6,
                effective_GB_s=2 * payload / center / 1e6)


def sweep(run, mib=128, copies=4, warmup=2, rounds=11):
    if mib < 1 or copies < 1 or mib * copies > 1024:
        raise ValueError("Use 1 to 1024 MiB total per buffer")
    if not 1 <= warmup <= 100 or not 3 <= rounds <= 1000:
        raise ValueError("Expected 1-100 warmups and 3-1000 timed rounds")
    rng = Random(42)
    order = [rng.sample(list(CONFIGS), len(CONFIGS)) for _ in range(warmup + rounds)]
    names = [name for row in order for name in row]
    trials = (Trial * len(names))(*(Trial(*CONFIGS[name]) for name in names))
    dev = Device()
    error = run(mib, copies, trials, len(names), ct.byref(dev))
    if error:
        raise RuntimeError(error.decode(errors="replace"))

    size = mib * 1024**2
    payload = size * copies
    samples = {key: [] for key in CONFIGS}
    for i, (name, trial) in enumerate(zip(names, trials)):
        if i >= warmup * len(CONFIGS):
            samples[name].append(trial)
    results = {}
    for name, group in samples.items():
        t = group[0]
        attrs = None
        if t.threads:
            if len({(s.active_blocks, s.registers) for s in group}) != 1:
                raise ValueError(f"Inconsistent attributes for {name}")
            if min(t.active_blocks, dev.max_threads) <= 0:
                raise ValueError(f"Missing occupancy estimate for {name}")
            attrs = dict(threads=t.threads, vector_bytes=t.width, unroll=t.unroll,
                         registers=t.registers, active_blocks_per_mp=t.active_blocks,
                         estimated_occupancy=t.active_blocks * t.threads / dev.max_threads)
        results[name] = dict(kernel=attrs,
                             event=summary([s.event_ms for s in group], payload),
                             wall=summary([s.wall_ms for s in group], payload))
    return dict(device=dev.name.decode(errors="replace"), device_index=dev.index,
                hip_runtime_version=dev.runtime, multiprocessors=dev.units, wave_size=dev.warp,
                max_threads_per_mp=dev.max_threads, l2_bytes=dev.l2,
                bytes_per_copy=size, copies=copies, payload_bytes=payload,
                effective_bytes=2 * payload,
                metric="Effective read + write GB/s, not measured DRAM traffic",
                verification="Every source and destination word checked after each batch, "
                             "destination initialized with complemented source before timing",
                verified_destination_bytes_per_batch=payload, warmup=warmup, rounds=rounds,
                order_including_warmup=order, results=results)


def benchmark(args):
    # Pin the runtime before loading the benchmark. The SDK and System32 may
    # contain different releases with the same DLL name.
    root = (Path(os.environ["HIP_PATH"]) / "bin" if args.runtime == "sdk"
            else Path(os.environ["SystemRoot"]) / "System32")
    path = (root / "amdhip64_6.dll").resolve(strict=True)
    runtime = ct.CDLL(str(path))
    lib = ct.CDLL(str(args.dll.resolve(strict=True)))
    get_handle = ct.windll.kernel32.GetModuleHandleW
    get_handle.argtypes, get_handle.restype = [ct.c_wchar_p], ct.c_void_p
    if get_handle(path.name) != runtime._handle:
        raise RuntimeError("Unexpected HIP runtime")
    fn = lib.bandwidth_sweep
    fn.argtypes = [ct.c_uint, ct.c_uint, ct.POINTER(Trial), ct.c_uint, ct.POINTER(Device)]
    fn.restype = ct.c_char_p
    report = sweep(fn, args.mib, args.copies, args.warmup, args.rounds)
    report.update(runtime=args.runtime, runtime_sha256=sha256(path.read_bytes()).hexdigest(),
                  dll_sha256=sha256(args.dll.read_bytes()).hexdigest())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dll", type=Path, default=Path("build/trellis-hip/bandwidth.dll"))
    parser.add_argument("--runtime", choices=("sdk", "system"), default="sdk")
    parser.add_argument("--mib", type=int, default=128, help="MiB per disjoint copy")
    parser.add_argument("--copies", type=int, default=4, help="Copies per timed batch")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=11)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(benchmark(args), indent=2, allow_nan=False)
    if args.out:
        args.out.write_text(result + "\n", encoding="utf-8")
    else:
        print(result)
