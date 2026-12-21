"""Run real GGUF expert projections on Vulkan without a CPU scheduler fallback."""
import ctypes as C
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from check_ldlq_gguf import (ROOT, EXPERTS, SHAPES, P, I, L, Init, Load, bind,
                             gguf, open_bank, add_experts, reference)


def check(libdir, path, bank, table, full=False, layer=7, bid=4):
    base = C.CDLL(str(libdir / "ggml-base.dll"))
    vk = C.CDLL(str(libdir / "ggml-vulkan.dll"))
    get_count = bind(vk, "ggml_backend_vk_get_device_count", I)
    describe = bind(vk, "ggml_backend_vk_get_device_description", None, I, P, C.c_size_t)
    name = C.create_string_buffer(256)
    for index in range(get_count()):
        describe(index, name, len(name))
        if b"RX 9070 XT" in name.value:
            break
    else:
        raise RuntimeError("RX 9070 XT required")
    dev = bind(vk, "ggml_backend_vk_init", P, C.c_size_t)(index)
    if not dev:
        raise RuntimeError("Vulkan init failed")
    print(name.value.decode())
    weights = P()
    reader = bind(base, "gguf_init_from_file", P, C.c_char_p, Load)(
        str(path).encode(), Load(False, C.pointer(weights)))
    assert reader and weights.value
    tensor = bind(base, "ggml_new_tensor_3d", P, P, I, L, L, L)
    data = bind(base, "ggml_get_data", P, P)
    get = bind(base, "ggml_get_tensor", P, P, C.c_char_p)
    upload = bind(base, "ggml_backend_tensor_set", None, P, P, C.c_size_t, C.c_size_t)
    download = bind(base, "ggml_backend_tensor_get", None, P, P, C.c_size_t, C.c_size_t)
    compute = bind(base, "ggml_backend_graph_compute", I, P, P)
    rng = np.random.default_rng(42)
    try:
        for step, label in enumerate(("up", "down")):
            rows, n = SHAPES[step]
            original = get(weights, f"blk.{bid}.ffn_{label}_exps.weight".encode())
            assert original
            for tokens in (1, 3):
                ctx = bind(base, "ggml_init", P, Init)(Init(8 << 20, None, True))
                buf = None
                try:
                    w = bind(base, "ggml_dup_tensor", P, P, P)(ctx, original)
                    count = len(EXPERTS)
                    nx = count if step else 1
                    x = rng.normal(size=(tokens, nx, n)).astype("f4")
                    indices = np.stack([rng.permutation(count) for _ in range(tokens)]).astype("i4")
                    ids = np.asarray(EXPERTS, dtype="i4")[indices] if full else indices
                    b = tensor(ctx, 0, n, nx, tokens)
                    idx = tensor(ctx, 26, count, tokens, 1)
                    out = bind(base, "ggml_mul_mat_id", P, P, P, P, P)(ctx, w, b, idx)
                    graph = bind(base, "ggml_new_graph", P, P)(ctx)
                    bind(base, "ggml_build_forward_expand", None, P, P)(graph, out)
                    buf = bind(base, "ggml_backend_alloc_ctx_tensors", P, P, P)(ctx, dev)
                    if not buf or not bind(base, "ggml_backend_supports_op", C.c_bool, P, P)(dev, out):
                        raise RuntimeError("Vulkan rejected Trellis2 operation")
                    upload(w, data(original), 0, bind(base, "ggml_nbytes", C.c_size_t, P)(original))
                    upload(b, x.ctypes.data, 0, x.nbytes)
                    upload(idx, ids.ctypes.data, 0, ids.nbytes)
                    actual = np.empty((tokens, count, rows), dtype="f4")
                    times = []
                    for _ in range(13):
                        start = time.perf_counter_ns()
                        if compute(dev, graph) != 0:
                            raise RuntimeError("Vulkan graph failed")
                        times.append((time.perf_counter_ns() - start) / 1000)
                    download(out, actual.ctypes.data, 0, actual.nbytes)
                    expected = np.empty_like(actual, dtype="f8")
                    for t in range(tokens):
                        for slot, i in enumerate(indices[t]):
                            expected[t,slot] = reference(bank[EXPERTS[i],step], x[t,slot % nx], table)
                    print(label, tokens, "tokens", "max_abs", np.max(np.abs(actual-expected)),
                          "median_us", np.median(times[3:]))
                    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=3e-5, equal_nan=False)
                finally:
                    if buf:
                        bind(base, "ggml_backend_buffer_free", None, P)(buf)
                    bind(base, "ggml_free", None, P)(ctx)
        if full:
            from trellis_cache_graph import check_cache
            check_cache(base, dev, [data(get(weights, f"blk.{bid}.ffn_{label}_exps.weight".encode()))
                                    for label in ("up", "down")], layer, bid, bank, table)
    finally:
        bind(base, "ggml_free", None, P)(weights)
        bind(base, "gguf_free", None, P)(reader)
        bind(base, "ggml_backend_free", None, P)(dev)


if __name__ == "__main__":
    if "--exports" in sys.argv:
        import json
        from export_trellis_amd import MOE_BLOCKS, sha
        dest = ROOT / "build/trellis2-amd"
        entries = json.loads((dest/"trellis2-index.json").read_bytes())
        assert entries
        for row in entries:
            layer, bid = row["layer"], row["block"]
            print("layer",layer,"block",bid)
            path = dest / row["file"]
            assert bid == MOE_BLOCKS[layer] and sha(path) == row["sha256"]
            folder = ROOT / f"results/runs/ldlq4096-x4-v1/layer{layer}"
            check(Path(sys.argv[1]).resolve(), path, open_bank(folder),
                  np.fromfile(folder / "tables.bin", "<f4"), True, layer, bid)
        sys.exit(0)
    full = "--full" in sys.argv
    if "--synthetic" in sys.argv:
        if full:
            raise ValueError("Synthetic smoke test uses ten experts")
        inc = ROOT / "trellis2-table.inc"
        if not inc.exists():
            inc = ROOT.parent / "llama.cpp/ggml/src/trellis2-table.inc"
        levels = "".join(inc.read_text().splitlines()[1:]).replace("f", "")
        table = np.array([float(v) for v in levels.split(",") if v.strip()], dtype="<f4")
        assert table.size == 4096
        rng = np.random.default_rng(20261220)
        bank = {}
        for expert in EXPERTS:
            for step in (0, 1):
                codes = rng.bytes(786432)
                scales = rng.uniform(.002, .02, 49152).astype("<f2").tobytes()
                bank[expert,step] = np.frombuffer(codes + scales, dtype="u1")
    else:
        folder = ROOT / "results/runs/ldlq4096-x4-v1/layer7"
        bank = open_bank(folder)
        table = np.fromfile(folder / "tables.bin", "<f4")
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        path = Path(tmp) / "experts.gguf"
        writer = gguf.GGUFWriter(path, "nemochonk")
        add_experts(writer, 7, bank, range(512) if full else EXPERTS)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        check(Path(sys.argv[1]).resolve(), path, bank, table, full)
