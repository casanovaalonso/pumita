"""Independent CPU oracle for the Windows Trellis2 ABI. Run from repository root."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np


SEED = 20261221
LEVEL_HASH = "ccf5da1fcfc0fc380f2d51db3054ed2da64ea109a046a8523e7c1946a86d039f"


def same(name, actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(f"{name} shape/dtype mismatch")
    if actual.dtype == np.float32:
        actual, expected = actual.view("<u4"), expected.view("<u4")
    diff = np.argwhere(actual != expected)
    if diff.size:
        idx = tuple(map(int, diff[0]))
        raise AssertionError(f"{name}{idx} got {actual[idx]}, expected {expected[idx]}")


def close(name, actual, expected, tolerance=1e-5):
    if actual.shape != expected.shape:
        raise AssertionError(f"{name} shape mismatch")
    error = float(np.max(np.abs(actual - expected)))
    if not error <= tolerance:
        raise AssertionError(f"{name} max error {error}")
    return error


def controls(levels):
    # 0xe4 encodes 0,1,2,3. After six more symbols no history survives.
    sample = np.zeros((1, 18), np.uint8)
    sample[0, 1:3] = [60, 228]
    expected = np.zeros((1, 64), "<u2")
    expected[0, :9] = [0, 1, 6, 27, 108, 432, 1728, 2816, 3072]
    states, _, _ = decode(sample, levels)
    same("known", states, expected)
    sample[0, 2] ^= 1
    changed, _, _ = decode(sample, levels)
    x = np.eye(64, dtype="<f4")
    dense = transform(x)
    close("orthogonal", dense @ dense.T, np.eye(64), 0)
    wrong = dense.copy()
    wrong[0] *= -1
    detections = {}
    for name, compare, bad, good in (("bit", same, changed, expected),
                                     ("sign", close, wrong, dense)):
        try:
            compare(name, bad, good)
        except AssertionError as error:
            detections[name] = str(error)
        else:
            raise AssertionError(f"Missed {name} mutation")
    return detections


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_levels(raw):
    tokens = raw.decode("ascii").partition("\n")[2].strip().rstrip(",").split(",")
    levels = np.array([float(t.strip().removesuffix("f")) for t in tokens], "<f4")
    if len(levels) != 4096 or digest(levels.tobytes()) != LEVEL_HASH:
        raise ValueError("Wrong reader FP32 table")
    return levels


def decode(blocks, levels):
    if blocks.dtype != np.uint8 or blocks.shape[1:] != (18,):
        raise ValueError("Expected 18 bytes per block")
    bits = blocks[:, 0].astype("<u2") + 256 * blocks[:, 1].astype("<u2")
    if np.any((bits == 0) | (bits >= 0x7c00)):
        raise ValueError("Expected positive finite FP16 scales")
    states = np.empty((len(blocks), 64), "<u2")
    state = np.zeros(len(blocks), "<u2")
    for step in range(64):
        pair = (blocks[:, 2 + step // 4] >> (2 * (step % 4))) & 3
        state = (state * 4 + pair) % 4096
        states[:, step] = state
    return states, bits, levels[states] * bits.view("<f2").astype("<f4")[:, None]


# engine_h64.comp uses natural Walsh order, shuffled input and signed columns.
H = np.array([[(-1.0)**((i & j).bit_count()) / 8 for j in range(64)]
              for i in range(64)], dtype="<f8")


def signs(cols):
    return np.array([(-1.0 if ((j * 2654435761) ^ (j*j * 2246822519)) & (1 << 31)
                      else 1.0) for j in range(1, cols + 1)])


def transform(x):
    rows, cols = x.shape
    grouped = (x * signs(cols)).reshape(rows, 64, -1).transpose(0, 2, 1)
    return (grouped @ H.T).reshape(rows, cols)


def inverse(y):
    rows, cols = y.shape
    grouped = y.reshape(rows, -1, 64) @ H
    return grouped.transpose(0, 2, 1).reshape(rows, cols) * signs(cols)


class Config(c.Structure):
    _fields_ = [("size", c.c_uint32), ("version", c.c_uint32), ("table", c.c_void_p),
                ("table_count", c.c_uint64), ("max_bytes", c.c_uint64)]


class Job(c.Structure):
    _fields_ = [("size", c.c_uint32), ("version", c.c_uint32),
                ("operation", c.c_uint32), ("reserved", c.c_uint32),
                ("rows", c.c_uint64), ("cols", c.c_uint64),
                ("input", c.c_void_p), ("input_bytes", c.c_uint64),
                ("output", c.c_void_p), ("output_bytes", c.c_uint64)]


DECODED = np.dtype([("states", "<u2", 64), ("scale_bits", "<u2"),
                    ("padding", "<u2"), ("values", "<f4", 64)])


def bind(path):
    dll = c.CDLL(str(path.resolve(strict=True)))
    dll.qa_create.argtypes = [c.POINTER(Config), c.POINTER(c.c_void_p)]
    dll.qa_create.restype = c.c_int32
    dll.qa_destroy.argtypes = [c.c_void_p]
    dll.qa_destroy.restype = None
    dll.qa_quantize.argtypes = [c.c_void_p, c.POINTER(Job)]
    dll.qa_quantize.restype = c.c_int32
    return dll


def invoke(dll, ctx, op, rows, cols, src, dst, *, reject=False, **changes):
    if not src.flags.c_contiguous or not dst.flags.c_contiguous:
        raise ValueError("Noncontiguous ABI buffer")
    job = Job(c.sizeof(Job), 1, op, 0, rows, cols, src.ctypes.data, src.nbytes,
              dst.ctypes.data, dst.nbytes)
    for key, value in changes.items():
        setattr(job, key, value)
    status = dll.qa_quantize(ctx, c.byref(job))
    if (status == 0) == reject:
        raise AssertionError(f"op={op} {rows=} {cols=} {changes=} {reject=} {status=}")
    return status


def compare(dll, ctx, levels):
    rng = np.random.default_rng(SEED)
    rows, cols = 2500, 256
    n = rows * (cols // 64)
    blocks = rng.integers(256, size=(n, 18), dtype="u1")
    scales = rng.integers(1, 0x7c00, size=n, dtype="<u2")
    scales[:4] = [1, 0x03ff, 0x0400, 0x7bff]
    blocks[:, :2] = scales.view("u1").reshape(n, 2)
    states, bits, values = decode(blocks, levels)
    decoded = np.zeros(n, DECODED)
    invoke(dll, ctx, 1, rows, cols, blocks, decoded)
    same("scale", decoded["scale_bits"], bits)
    same("states", decoded["states"], states)
    same("FP32", decoded["values"], values)

    symbols = np.column_stack((blocks[:, :2], (states % 4).astype("u1")))
    packed = np.zeros_like(blocks)
    invoke(dll, ctx, 3, rows, cols, symbols, packed)
    same("packed", packed, blocks)

    x = rng.standard_normal((rows, cols))
    x = (0.999 * x / np.linalg.norm(x, axis=1, keepdims=True)).astype("<f4")
    max_norm = float(np.linalg.norm(x.astype("<f8"), axis=1).max())
    if max_norm > 1:
        raise AssertionError(max_norm)
    y = np.full_like(x, np.nan)
    invoke(dll, ctx, 2, rows, cols, x, y)
    h_error = close("H64", y, transform(x))

    # Additional reader check. Normalize by each source block's norm because
    # large, finite FP16 scales lie outside the unit-ball H64 test.
    weights = np.full_like(x, np.nan)
    invoke(dll, ctx, 4, rows, cols, blocks, weights)
    source = levels[states].astype("<f8") * bits.view("<f2")[:, None]
    norms = np.linalg.norm(source, axis=1).reshape(rows, 1, -1)
    delta = (weights - inverse(source.reshape(rows, cols))).reshape(rows, 64, -1)
    inverse_error = close("transpose", delta / norms, np.zeros_like(delta))
    return dict(blocks=n, rows=rows, cols=cols, seed=SEED, block_sha256=digest(blocks),
                input_sha256=digest(x), h64_error=h_error, max_row_norm=max_norm,
                normalized_transpose_error=inverse_error, exact_fp32=n * 64,
                exact_states=n * 64, exact_scales=n, exact_packed_bytes=blocks.size)


def exercise(dll, levels):
    config = Config(c.sizeof(Config), 1, levels.ctypes.data, len(levels), 2**64 - 1)
    ctx = c.c_void_p()
    status = dll.qa_create(c.byref(config), c.byref(ctx))
    if status or not ctx.value:
        raise AssertionError(f"qa_create status={status}")
    try:
        results = compare(dll, ctx, levels)
        block = np.zeros(18, "u1")
        block[1] = 60
        out = np.zeros(1, DECODED)
        rejected = {}
        for key, value in dict(size=1, version=2, input_bytes=17,
                               output_bytes=387).items():
            rejected[key] = invoke(dll, ctx, 1, 1, 64, block, out, reject=True,
                                   **{key: value})
        for cols in (0, 63, 65):
            rejected[f"cols_{cols}"] = invoke(dll, ctx, 1, 1, cols, block, out,
                                               reject=True)
        for bits in (0, 0x8000, 0xbc00, 0x7c00, 0x7e00):
            block[:2] = [bits % 256, bits // 256]
            rejected[hex(bits)] = invoke(dll, ctx, 1, 1, 64, block, out, reject=True)
        for value in (np.nan, np.inf, -np.inf):
            x = np.zeros(64, "<f4")
            x[32] = value
            rejected[str(value)] = invoke(dll, ctx, 2, 1, 64, x, np.zeros_like(x),
                                          reject=True)
        results["rejected"] = rejected
    finally:
        dll.qa_destroy(ctx)
    config.max_bytes = 1
    ctx = c.c_void_p()
    status = dll.qa_create(c.byref(config), c.byref(ctx))
    if status or not ctx.value:
        raise AssertionError(f"qa_create for limited job status={status}")
    try:
        block[1] = 60
        status = invoke(dll, ctx, 1, 1, 64, block, out, reject=True)
        if status != 4:  # QA_LIMIT
            raise AssertionError(f"expected QA_LIMIT, got {status}")
    finally:
        dll.qa_destroy(ctx)
    rejected["max_bytes"] = status
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, type=Path)
    parser.add_argument("--dll", required=True, type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    folder = Path("results/runs") / ("p02-reference-" + uuid.uuid4().hex)
    folder.mkdir(parents=True, exist_ok=False)
    report = dict(argv=sys.argv, python=sys.version, numpy=np.__version__,
                  script_sha256=digest(Path(__file__).read_bytes()), passed=False)
    print(folder, flush=True)
    try:
        raw = args.table.read_bytes()
        report["table_file_sha256"] = digest(raw)
        levels = read_levels(raw)
        report["levels_sha256"] = LEVEL_HASH
        report["mutations"] = controls(levels)
        report["dll_sha256"] = digest(args.dll.read_bytes())
        report.update(exercise(bind(args.dll), levels))
        report["passed"] = True
    except Exception as exc:
        report["error"] = repr(exc)
        raise
    finally:
        report["seconds"] = time.perf_counter() - start
        result = json.dumps(report, indent=2, allow_nan=False)
        with (folder / "reference.json").open("x", encoding="utf-8") as file:
            print(result, file=file)
        print(result)


if __name__ == "__main__":
    main()
