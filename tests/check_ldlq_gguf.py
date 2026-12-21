"""Run from the repo root with the fork's gguf-py and CPU-only Windows DLLs."""
import ctypes as C
from pathlib import Path
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT.parent / "llama.cpp/gguf-py")]
import gguf
from ldlq_gguf import SHAPES, open_bank, add_experts

EXPERTS = (0, 1, 21, 63, 128, 255, 256, 357, 490, 511)
P, I, L = C.c_void_p, C.c_int, C.c_int64


class Init(C.Structure):
    _fields_ = [("size", C.c_size_t), ("buffer", P), ("no_alloc", C.c_bool)]


class Load(C.Structure):
    _fields_ = [("no_alloc", C.c_bool), ("ctx", C.POINTER(P))]


def bind(lib, name, result, *args):
    f = getattr(lib, name)
    f.restype, f.argtypes = result, args
    return f


def reference(blob, x, table):
    # Independent sliding windows and explicit Hadamard matrix on activations.
    n = len(x)
    if blob.size % 18 or (blob.size // 18 * 64) % n:
        raise ValueError("Invalid Trellis2 matrix size")
    code_bytes = blob.size // 18 * 16
    symbols = ((blob[:code_bytes, None] >> np.arange(0, 8, 2)) & 3).reshape(-1, 64)
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(symbols, ((0, 0), (5, 0))), 6, axis=1)
    weights = table[windows @ [1024, 256, 64, 16, 4, 1]]
    scales = blob[code_bytes:].view("<f2").astype("f8")
    j = np.arange(1, n+1, dtype="u4")
    sign = ((j*2654435761) ^ (j*j*2246822519)) >> 31
    h = np.array([[1.]])
    for _ in range(6):
        h = np.kron(h, [[1., 1.], [1., -1.]])
    rotated = h @ (x * (1. - 2.*sign)).reshape(64, -1) / 8.
    return (weights * scales[:, None]).reshape(-1, n) @ rotated.T.ravel()


def check(path, bank, table, libdir):
    base = C.CDLL(str(libdir / "ggml-base.dll"))
    cpu = C.CDLL(str(libdir / "ggml-cpu.dll"))
    validate = bind(base, "ggml_validate_row_data", C.c_bool, I, P, C.c_size_t)
    kind = gguf.GGMLQuantizationType.TRELLIS2
    block = np.zeros(9, dtype="<u2")
    for scale in (0, 0x8000, 0xbc00, 0x7c00, 0x7e00):
        block[0] = scale
        assert not validate(kind, block.ctypes.data, block.nbytes)
    block[0] = 0x3c00
    assert validate(kind, block.ctypes.data, block.nbytes)
    weights = P()
    reader = bind(base, "gguf_init_from_file", P, C.c_char_p, Load)(
        str(path).encode(), Load(False, C.pointer(weights)))
    assert reader and weights.value
    ctx = bind(base, "ggml_init", P, Init)(Init(32 << 20, None, False))
    tensor = bind(base, "ggml_new_tensor_3d", P, P, I, L, L, L)
    data = bind(base, "ggml_get_data", P, P)
    get = bind(base, "ggml_get_tensor", P, P, C.c_char_p)
    rng = np.random.default_rng(42)
    try:
        for step, name in enumerate(("up", "down")):
            rows, n = SHAPES[step]
            w = get(weights, f"blk.4.ffn_{name}_exps.weight".encode())
            assert w
            x = rng.normal(size=(len(EXPERTS) if step else 1, n)).astype("f4")
            ids = np.arange(len(EXPERTS) - 1, -1, -1, dtype="i4")
            b, idx = tensor(ctx, 0, n, len(x), 1), tensor(ctx, 26, len(ids), 1, 1)
            C.memmove(data(b), x.ctypes.data, x.nbytes)
            C.memmove(data(idx), ids.ctypes.data, ids.nbytes)
            out = bind(base, "ggml_mul_mat_id", P, P, P, P, P)(ctx, w, b, idx)
            graph = bind(base, "ggml_new_graph", P, P)(ctx)
            bind(base, "ggml_build_forward_expand", None, P, P)(graph, out)
            status = bind(cpu, "ggml_graph_compute_with_ctx", I, P, P, I)(ctx, graph, 2)
            if status != 0:
                raise RuntimeError(f"GGML graph failed with status {status}")
            actual = np.ctypeslib.as_array((C.c_float * (len(ids)*rows)).from_address(data(out))).reshape(len(ids), rows)
            for slot, expert in enumerate(reversed(EXPERTS)):
                expected = reference(bank[expert, step], x[slot % len(x)], table)
                print(name, expert, "max_abs", np.max(np.abs(actual[slot] - expected)), flush=True)
                np.testing.assert_allclose(actual[slot], expected, atol=2e-5, rtol=3e-5, equal_nan=False)
    finally:
        for pool in (ctx, weights):
            bind(base, "ggml_free", None, P)(pool)
        bind(base, "gguf_free", None, P)(reader)


def main():
    folder = ROOT / "results/runs/ldlq4096-x4-v1/layer7"
    bank = open_bank(folder)
    table = np.fromfile(folder / "tables.bin", "<f4")
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        path = Path(tmp) / "experts.gguf"
        writer = gguf.GGUFWriter(path, "nemochonk")
        add_experts(writer, 7, bank, EXPERTS)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        check(path, bank, table, Path(sys.argv[1]).resolve())


if __name__ == "__main__":
    main()
