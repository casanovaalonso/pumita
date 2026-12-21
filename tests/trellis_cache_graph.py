"""Compare the full expert graph with a resident bank and bounded Vulkan slots."""
import ctypes as C
import hashlib

import time
import numpy as np
from check_ldlq_gguf import ROOT, P, I, L, Init, bind, gguf, reference
from trellis_cache import ExpertSlots

MATRIX = 884736


def replay(base, dev, weights, routes, inputs, capacity, bid, *, batch_samples=None, step_samples=None):
    tokens = 1 if batch_samples is None else len(routes)
    ctx = bind(base, "ggml_init", P, Init)(Init(8 << 20, None, True))
    buf = None
    cache = ExpertSlots(capacity * 2 * MATRIX, 2 * MATRIX)
    try:
        tensor = bind(base, "ggml_new_tensor_3d", P, P, I, L, L, L)
        mm = bind(base, "ggml_mul_mat_id", P, P, P, P, P)
        scale = bind(base, "ggml_scale", P, P, P, C.c_float)
        unary = [bind(base, "ggml_"+name, P, P, P) for name in ("tanh", "relu", "sqr")]
        kind = gguf.GGMLQuantizationType.TRELLIS2
        up = tensor(ctx, kind, 768, 4096, capacity)
        down = tensor(ctx, kind, 4096, 768, capacity)
        x = tensor(ctx, 0, 768, 1, tokens)
        ids = tensor(ctx, 26, 10, tokens, 1)
        h = mm(ctx, up, x, ids)
        h = scale(ctx, unary[0](ctx, scale(ctx, h, 1/16)), 16)
        h = unary[2](ctx, unary[1](ctx, h))
        y = mm(ctx, down, h, ids)
        graph = bind(base, "ggml_new_graph", P, P)(ctx)
        bind(base, "ggml_build_forward_expand", None, P, P)(graph, y)
        buf = bind(base, "ggml_backend_alloc_ctx_tensors", P, P, P)(ctx, dev)
        if not buf:
            raise RuntimeError("Graph allocation failed")
        send = bind(base, "ggml_backend_tensor_set", None, P, P, C.c_size_t, C.c_size_t)
        read = bind(base, "ggml_backend_tensor_get", None, P, P, C.c_size_t, C.c_size_t)
        compute = bind(base, "ggml_backend_graph_compute", I, P, P)

        def upload(block, expert, slot):
            for dst, host in zip((up,down), weights):
                send(dst, host + expert*MATRIX, slot*MATRIX, MATRIX)

        if capacity == 512:
            for dst, host in zip((up,down), weights):
                send(dst, host, 0, 512*MATRIX)
        out = np.empty((len(routes), 10, 768), dtype="f4")
        if batch_samples is not None:
            assert capacity == 512 and routes.flags.c_contiguous and inputs.flags.c_contiguous
            assert routes.shape == (tokens,10) and routes.dtype == np.int32
            assert inputs.shape == (tokens,768) and inputs.dtype == np.float32
            send(ids, routes.ctypes.data, 0, routes.nbytes)
            send(x, inputs.ctypes.data, 0, inputs.nbytes)
            for i in range(7):
                start = time.perf_counter_ns()
                if compute(dev, graph) != 0:
                    raise RuntimeError("Batch graph execution failed")
                if i >= 2:
                    batch_samples.append((time.perf_counter_ns()-start)/1e6)
            read(y, out.ctypes.data, 0, out.nbytes)
            assert np.isfinite(out).all() and np.any(out)
            return out
        start = time.perf_counter()
        for i, (row, z) in enumerate(zip(routes, inputs)):
            slots = row if capacity == 512 else cache.prepare(bid, row, upload)
            send(ids, slots.ctypes.data, 0, slots.nbytes)
            send(x, z.ctypes.data, 0, z.nbytes)
            if step_samples is not None:
                begin = time.perf_counter_ns()
            if compute(dev, graph) != 0:
                raise RuntimeError("Graph execution failed")
            if step_samples is not None:
                step_samples.append((time.perf_counter_ns()-begin)/1e6)
            read(y, out[i].ctypes.data, 0, out[i].nbytes)
        elapsed = time.perf_counter() - start
        print("slots", capacity, "hits", cache.hits, "misses", cache.misses,
              "MiB transferred after preload", cache.transferred/(1<<20), "seconds", elapsed)
        assert np.isfinite(out).all() and np.any(out)
        return out
    finally:
        if buf:
            bind(base, "ggml_backend_buffer_free", None, P)(buf)
        bind(base, "ggml_free", None, P)(ctx)


def check_cache(base, dev, weights, layer, bid, bank, table):
    trace = sorted((ROOT/'build/scale/traces').glob(f'*/{layer}.npz'))[0]
    with np.load(trace) as z:
        ids = z['ids'][0, :64].copy()
        inputs = z['z'][0, :64].copy()
    baseline = replay(base, dev, weights, ids, inputs, 512, bid)
    print("Resident SHA256", hashlib.sha256(baseline.tobytes()).hexdigest())
    expected = []
    for expert in ids[0]:
        h = reference(bank[expert,0], inputs[0], table)
        h = np.maximum(16*np.tanh(h/16), 0)**2
        expected.append(reference(bank[expert,1], h, table))
    err = np.linalg.norm(baseline[0]-expected)/np.linalg.norm(expected)
    print("full graph relative L2",err)
    assert err < 1e-4
    for capacity in (10, 64):
        actual = replay(base, dev, weights, ids, inputs, capacity, bid)
        np.testing.assert_array_equal(actual, baseline)
    print("Cache parity: exact", baseline.size)
