"""Opt-in Qwen4 BF16 rocBLAS benchmark. Never writes a production bank."""
import argparse
from contextlib import contextmanager
import ctypes as ct
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from statistics import median
import sys
from time import perf_counter


def environment(env):
    device = env.get("HIP_VISIBLE_DEVICES", "")
    if not device.isascii() or not device.isdecimal():
        raise ValueError("Select exactly one HIP device by index")
    settings = dict(OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="6")
    if any(env.get(k) != v for k, v in settings.items()):
        raise ValueError(f"Match the BF16 worker's environment before launching Python: {settings}")
    return dict(HIP_VISIBLE_DEVICES=device, **settings)


if __name__ == "__main__" and "--help" not in sys.argv and "-h" not in sys.argv:
    environment(os.environ)  # Check the BLAS environment before importing NumPy.

import numpy as np

from qwen_bf16_encode import (EXPERTS, MID, ROOT, SIZE, TABLE_SHA256, TOKENS, WIDTH,
                              bf16, check_bank, digest, encode_layer, read_capture,
                              resume, routed_rows)
from qwen_bf16_shards import LAYERS, _unique, layer_weights, load_inventory
from qwen_moment_parity import compare_grams, compare_packed
from qwen_h64 import BATCH, load_levels
from qwen_hip_sdk import check_encoder_imports, load_runtime

WORK = ROOT / "build/qwen4-bf16-full"
DLL = ROOT / "build/trellis-hip/qwen-rocblas721/qwen_rocblas.dll"
CONTROL = ROOT / "build/trellis-hip/qwen-quality/hip721/refined"


@contextmanager
def exclusive(work):
    """Same non-blocking byte-range lock as the production worker."""
    import msvcrt
    if not (work/"banks/manifest.json").is_file():
        raise ValueError("Complete the BF16 sweep before using the GPU")
    with (work/"gpu.lock").open("r+b") as lock:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def routes(rows, tokens):
    for r in rows:
        if (r.ndim != 1 or r.dtype.kind not in "iu" or
                (r.size and (r[0] < 0 or r[-1] >= tokens or np.any(r[1:] <= r[:-1])))):
            raise ValueError("Expected stable, unique token indices")
    offsets = np.cumsum([0, *map(len, rows)], dtype=np.int64)
    if offsets[-1] > tokens*8:
        raise ValueError("Too many routes")
    return np.concatenate(rows).astype("<u4"), offsets.astype("<u4")


def validate(gu, down, x, rows, depth):
    n = len(rows)
    if (depth not in (1, 2) or not 1 <= n <= EXPERTS or not 1 <= len(x) <= TOKENS
            or (down is not None and (n != EXPERTS or n % BATCH)) or (down is None and n > BATCH)):
        raise ValueError("Invalid BF16 pipeline dimensions")
    arrays = [(x, (len(x), WIDTH)), (gu, (n, 2*MID, WIDTH))]
    if down is not None:
        arrays.append((down, (n, WIDTH, MID)))
    for data, shape in arrays:
        if data.dtype != np.dtype("<u2") or data.shape != shape or not data.flags.c_contiguous:
            raise ValueError("Expected contiguous BF16 input in model order")


def require_same(a, b):
    if not np.array_equal(a, b):
        raise ValueError("Changing the schedule changed the packed bytes")


def check(message):
    if message:
        raise RuntimeError(message.decode(errors="replace"))


class Resident:
    def __init__(self, path, table):
        self.table = np.ascontiguousarray(table, dtype="<f4")
        if self.table.shape != (4096,) or sha256(self.table).hexdigest() != TABLE_SHA256:
            raise ValueError("Unexpected Trellis table")
        hip_bin = Path(os.environ["HIP_PATH"]).resolve()/"bin"
        with os.add_dll_directory(str(hip_bin)):
            self.hip, self.version = load_runtime(hip_bin)
            self.blas = ct.WinDLL(str(hip_bin/"rocblas.dll"))
            self.dll = lib = check_encoder_imports(path)
        if lib.trellis_mode() != 2 or lib.trellis_ablation() != 3:
            raise ValueError("Expected circular Trellis with reranking and refinement")
        p, u = ct.c_void_p, ct.c_uint32
        common = [p, p, p, u, u, u, p]
        lib.qwen_grams.argtypes = [*common, p, p]
        lib.qwen_pack.argtypes = [*common, p, p, u, p, ct.c_size_t, p]
        lib.qwen_grams.restype = lib.qwen_pack.restype = ct.c_char_p

    def grams(self, gu, x, rows):
        validate(gu, None, x, rows, 1)
        ids, offsets = routes(rows, len(x))
        g = np.empty((len(rows), WIDTH, WIDTH), "<f4")
        h = np.empty((len(rows), MID, MID), "<f4")
        check(self.dll.qwen_grams(x.ctypes.data, ids.ctypes.data, offsets.ctypes.data,
              len(ids), len(x), len(rows), gu.ctypes.data, g.ctypes.data, h.ctypes.data))
        return g, h

    def pack(self, gu, down, x, rows, depth):
        start = perf_counter()
        validate(gu, down, x, rows, depth)
        ids, offsets = routes(rows, len(x))
        bank = np.empty((len(rows), 3, SIZE), "u1")
        stats = np.zeros(2, "<f8")
        check(self.dll.qwen_pack(x.ctypes.data, ids.ctypes.data, offsets.ctypes.data,
              len(ids), len(x), len(rows), gu.ctypes.data, down.ctypes.data,
              self.table.ctypes.data, depth, bank.ctypes.data, bank.nbytes, stats.ctypes.data))
        elapsed = perf_counter()-start
        check_bank(bank)
        return bank, dict(seconds=elapsed, producer_seconds=stats[0], consumer_seconds=stats[1])


def smoke(device):
    """Sparse gate/up oracle, including a zero-count expert and a noncontiguous route."""
    x = np.zeros((3, WIDTH), "<u2")
    x[:, :2] = np.array([[1, 2], [5, 6], [3, 4]], "<f4").view("<u4") >> 16
    gu = np.zeros((2, 2*MID, WIDTH), "<u2")
    gu[1, 0, 0] = 0x3f80
    gu[1, MID, 1] = 0x3f80
    g, h = device.grams(gu, x, [np.array([], "i8"), np.array([0, 2])])
    np.testing.assert_array_equal(g[0], np.eye(WIDTH, dtype="f"))
    np.testing.assert_array_equal(h[0], np.eye(MID, dtype="f"))
    expected = np.zeros_like(g[1])
    expected[:2, :2] = [[10, 14], [14, 20]]
    np.testing.assert_array_equal(g[1], expected)
    expected = np.zeros_like(h[1])
    expected[0, 0] = (2/(1+np.exp(-1)))**2 + (12/(1+np.exp(-3)))**2
    np.testing.assert_allclose(h[1], expected, rtol=2e-6, atol=0)


def probe(device, gu, x, rows, counts):
    from qwen_h64 import hidden, moment
    order = np.argsort(counts, kind="stable")
    chosen = order[[0, len(order)//2, -1]]
    sample = [rows[i] for i in chosen]
    g, h = device.grams(gu[chosen], x, sample)
    g0, h0 = np.empty_like(g), np.empty_like(h)
    for k, (i, idx) in enumerate(zip(chosen, sample)):
        a, w = bf16(x[idx]), bf16(gu[i])
        g0[k] = moment(a)
        h0[k] = moment(hidden(a, w[:MID], w[MID:]))
    return dict(experts=chosen.tolist(), counts=counts[chosen].tolist(),
                input=compare_grams(g0, g), hidden=compare_grams(h0, h))


def validate_manifest(manifest):
    from qwen_bf16_encode import require_fields
    from qwen_bf16_run import BASE_HEADER
    require_fields(manifest, dict(format="trellis-h64-circular-v1", table_sha256=TABLE_SHA256,
                                  base_header_sha256=BASE_HEADER))
    layers = manifest.get("layers")
    if (not isinstance(layers, dict) or set(layers) != set(map(str, range(LAYERS)))
            or any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v)
                   for v in layers.values())):
        raise ValueError("Invalid BF16 bank manifest")


def validate_report(path, work):
    if path.exists() or not path.parent.is_dir() or path.resolve().is_relative_to(work.resolve()):
        raise ValueError("Use a new report file outside the BF16 worker directory")


def inputs(work, root, layer):
    from qwen_bf16_run import check_chain
    from qwen_bf16_encode import FIT_SHA256
    inv = load_inventory(root, work/"inventory.json")
    if check_chain(work/"capture", inv, 16, FIT_SHA256) != LAYERS:
        raise ValueError("Incomplete BF16 capture chain")
    manifest = json.loads((work/"banks/manifest.json").read_bytes(), object_pairs_hook=_unique)
    validate_manifest(manifest)
    gu, down, router = layer_weights(root, inv, layer)
    x, ids, meta = read_capture(work/"capture", inv, layer)
    rows = routed_rows(ids)
    counts = np.array(list(map(len, rows)))
    shards = {Path(t.filename).name for t in (gu, down, router)}
    meta.update(format="trellis-h64-circular-v1", source="BF16", captures="BF16",
                table_sha256=TABLE_SHA256,
                shard_sha256={k: inv["shards"][k]["sha256"] for k in sorted(shards)},
                router_sha256=sha256(router).hexdigest(), calibration_counts=counts.tolist(),
                unseen=np.flatnonzero(counts == 0).tolist(), mode=3, device_adaptive=True,
                bank_sha256=manifest["layers"][str(layer)])
    record = resume(work/"banks", meta)
    if not record:
        raise ValueError("Missing reference bank")
    reference = np.memmap(work/"banks"/f"layer-{layer:02}.bin", mode="r",
                          dtype="u1", shape=(EXPERTS, 3, SIZE))
    meta["reference_encoder_sha256"] = record["encoder_sha256"]
    return gu, down, x, rows, counts, reference, meta


def benchmark(args):
    settings = environment(os.environ)
    gu, down, x, rows, counts, reference, meta = inputs(args.work, args.root, args.layer)
    device = Resident(args.dll, load_levels())
    meta.update(encoder_sha256=digest(args.encoder/"trellis_tiled.dll"),
                hip_runtime=device.version, hip_sha256=digest(Path(device.hip._name)),
                rocblas_sha256=digest(Path(device.blas._name)))
    smoke(device)
    result = dict(control=meta, candidate_sha256=digest(args.dll), numpy=np.__version__,
                  environment=settings, samples=[], probe=probe(device, gu, x, rows, counts))
    # Retain exactly one in-memory candidate. No candidate can enter banks/.
    candidate = None
    for i in range(args.rounds):
        names = ["control", "serial", "overlap"]
        for name in names[i%3:] + names[:i%3]:
            if name == "control":
                bank, times = encode_layer(args.encoder, gu, down, x, rows, counts, meta["encoder_sha256"])
                times["seconds"] = times["seconds_with_moments_and_first_batch_repeat"]
                if not np.array_equal(bank, reference):
                    raise ValueError("Fresh control did not reproduce the saved bank")
            else:
                bank, times = device.pack(gu, down, x, rows, 1 if name == "serial" else 2)
                if candidate is None:
                    candidate = bank
                else:
                    require_same(candidate, bank)
            sample = dict(round=i, arm=name, sha256=sha256(bank).hexdigest(), **times)
            result["samples"].append(sample)
            print(json.dumps(sample), flush=True)
    result["packed"] = compare_packed(reference, candidate)
    t = {name: median(s["seconds"] for s in result["samples"] if s["arm"] == name)
         for name in names}
    result.update(median_seconds=t, control_over_overlap=t["control"]/t["overlap"],
                  serial_over_overlap=t["serial"]/t["overlap"])
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(result, f, allow_nan=False, indent=2)
    print(json.dumps(dict(packed=result["packed"], median_seconds=t)), flush=True)
    if not result["packed"]["exact"]:
        raise SystemExit("Bank differs from the control. Keep the CPU reference and inspect the report.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"build/Qwen4-35B-A3B-BF16")
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--encoder", type=Path, default=CONTROL)
    p.add_argument("--dll", type=Path, default=DLL)
    p.add_argument("--layer", type=int, required=True, choices=range(LAYERS))
    p.add_argument("--rounds", type=int, default=3, choices=range(1, 11))
    p.add_argument("--report", type=Path, required=True)
    args = p.parse_args()
    validate_report(args.report, args.work)
    with exclusive(args.work):
        benchmark(args)
