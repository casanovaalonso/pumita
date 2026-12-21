"""Exercise Qwen4 routed experts with synthetic Trellis2 data on Vulkan."""
import argparse
import ctypes as C
from hashlib import sha256
from pathlib import Path

import numpy as np
from check_ldlq_gguf import ROOT, P, I, L, Init, bind, gguf, reference
from ldlq_gguf import pack_matrix


def router_weights(path):
    reader = gguf.GGUFReader(path)
    if (reader.fields["qwen4exp.expert_count"].contents() != 256 or
            reader.fields["qwen4exp.expert_used_count"].contents() != 8):
        raise ValueError("Expected Qwen4 top-8 of 256")
    gate = next(t for t in reader.tensors if t.name == "blk.0.ffn_gate_inp.weight")
    if gate.tensor_type != gguf.GGMLQuantizationType.F32 or gate.data.shape != (256, 2048):
        raise ValueError("Unexpected router")
    print("router SHA256", sha256(gate.data.tobytes()).hexdigest())
    return gate.data.astype("f8")


def check(base, dev, table, tokens, router=None):
    ctx = bind(base, "ggml_init", P, Init)(Init(8 << 20, None, True))
    buf = None
    try:
        tensor = bind(base, "ggml_new_tensor_3d", P, P, I, L, L, L)
        mm = bind(base, "ggml_mul_mat_id", P, P, P, P, P)
        swiglu = bind(base, "ggml_swiglu_split", P, P, P, P)
        send = bind(base, "ggml_backend_tensor_set", None, P, P, C.c_size_t, C.c_size_t)
        read = bind(base, "ggml_backend_tensor_get", None, P, P, C.c_size_t, C.c_size_t)
        kind = gguf.GGMLQuantizationType.TRELLIS2
        shapes = [(512, 2048), (512, 2048), (2048, 512)]
        weights = [tensor(ctx, kind, n, rows, 256) for rows, n in shapes]
        x = tensor(ctx, 0, 2048, 1, tokens)
        ids = tensor(ctx, 26, 8, tokens, 1)
        gate, up = (mm(ctx, w, x, ids) for w in weights[:2])
        hidden = swiglu(ctx, gate, up)
        out = mm(ctx, weights[2], hidden, ids)
        ops = [gate, up, hidden, out]
        if router is not None:
            # Mirror llama-graph's expert weighting and strided per-slot views.
            weights_in = tensor(ctx, 0, 1, 8, tokens)
            weighted = bind(base, "ggml_mul", P, P, P, P)(ctx, out, weights_in)
            view = bind(base, "ggml_view_2d", P, P, P, L, L, C.c_size_t, C.c_size_t)
            add = bind(base, "ggml_add", P, P, P, P)
            stride = 2048 * C.sizeof(C.c_float)
            ops.append(weighted)
            for slot in range(8):
                part = view(ctx, weighted, 2048, tokens, 8*stride, slot*stride)
                combined = part if slot == 0 else add(ctx, combined, part)
                if slot:
                    ops.append(combined)
        graph = bind(base, "ggml_new_graph", P, P)(ctx)
        bind(base, "ggml_build_forward_expand", None, P, P)(graph, ops[-1])
        buf = bind(base, "ggml_backend_alloc_ctx_tensors", P, P, P)(ctx, dev)
        supports = bind(base, "ggml_backend_supports_op", C.c_bool, P, P)
        if not buf or not all(supports(dev, op) for op in ops):
            raise RuntimeError("Unsupported Vulkan expert graph")
        rng = np.random.default_rng(42)
        routes = np.stack([np.roll([255, 0, 127, 128, 9, 86, 33, 241], i) for i in range(tokens)]).astype("i4")
        inputs = rng.standard_normal((tokens, 2048), dtype="f4")
        if router is not None:
            logits = inputs.astype("f8") @ router.T
            routes = np.argsort(-logits, axis=1, kind="stable")[:, :8].astype("i4")
            top = np.take_along_axis(logits, routes, axis=1)
            prob = np.exp(top - top[:, :1])
            prob /= prob.sum(axis=1, keepdims=True)
            coefficients = np.ascontiguousarray(prob, dtype="f4")
            send(weights_in, coefficients.ctypes.data, 0, coefficients.nbytes)
        send(x, inputs.ctypes.data, 0, inputs.nbytes)
        send(ids, routes.ctypes.data, 0, routes.nbytes)
        bank = {}
        for expert in np.unique(routes):
            for j, shape in enumerate(shapes):
                groups = shape[0] * shape[1] // 64
                codes = rng.bytes(groups * 16)
                scales = rng.uniform(.002, .02, groups).astype("<f2")
                blob = np.frombuffer(codes + scales.tobytes(), dtype="u1")
                bank[expert, j] = blob
                data = pack_matrix(blob, shape)
                send(weights[j], data.ctypes.data, int(expert)*data.nbytes, data.nbytes)
        if bind(base, "ggml_backend_graph_compute", I, P, P)(dev, graph):
            raise RuntimeError("Vulkan execution failed")
        actual = np.empty((tokens, 8, 2048), dtype="f4")
        read(out, actual.ctypes.data, 0, actual.nbytes)
        expected = np.empty_like(actual, dtype="f8")
        for t, row in enumerate(routes):
            for slot, expert in enumerate(row):
                g, u = (reference(bank[expert, j], inputs[t], table) for j in (0, 1))
                expected[t, slot] = reference(bank[expert, 2], g*u/(1+np.exp(-g)), table)
        rel = np.linalg.norm(actual-expected) / np.linalg.norm(expected)
        print(tokens, "tokens", actual.size, "values", "relative L2", rel, "max_abs", np.max(abs(actual-expected)))
        np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=3e-5, equal_nan=False)
        assert rel < 1e-4
        if router is not None:
            target = np.einsum("te,ted->td", prob, expected)
            result = np.empty((tokens, 2048), dtype="f4")
            read(combined, result.ctypes.data, 0, result.nbytes)
            np.testing.assert_allclose(result, target, atol=2e-5, rtol=3e-5, equal_nan=False)
            error = np.linalg.norm(result-target) / np.linalg.norm(target)
            print("combined", result.size, "values", "experts", np.unique(routes).size, "relative L2", error)
            assert error < 1e-4
    finally:
        if buf:
            bind(base, "ggml_backend_buffer_free", None, P)(buf)
        bind(base, "ggml_free", None, P)(ctx)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("libdir", type=Path)
    parser.add_argument("--router-gguf", type=Path, help="Use the real layer-0 router on synthetic inputs")
    args = parser.parse_args()
    libdir = args.libdir.resolve()
    router = router_weights(args.router_gguf) if args.router_gguf else None
    base = C.CDLL(str(libdir / "ggml-base.dll"))
    vk = C.CDLL(str(libdir / "ggml-vulkan.dll"))
    table = np.fromfile(ROOT/"results/runs/ldlq4096-x4-v1/layer7/tables.bin", "<f4")
    assert table.size == 4096
    name = C.create_string_buffer(256)
    for i in range(bind(vk, "ggml_backend_vk_get_device_count", I)()):
        bind(vk, "ggml_backend_vk_get_device_description", None, I, P, C.c_size_t)(i, name, len(name))
        if b"RX 9070 XT" in name.value:
            break
    else:
        raise RuntimeError("RX 9070 XT required")
    dev = bind(vk, "ggml_backend_vk_init", P, C.c_size_t)(i)
    if not dev:
        raise RuntimeError("Vulkan init failed")
    try:
        for count in (1, 4):
            check(base, dev, table, count, router)
    finally:
        bind(base, "ggml_backend_free", None, P)(dev)
