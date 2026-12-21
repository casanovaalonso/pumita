"""RX 9070 XT, real Trellis2 GGUF, repeated projections per synchronous GGML graph."""
import ctypes as C
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from check_ldlq_gguf import ROOT, P, I, L, Init, bind, gguf

REPEAT = 12
COUNT = 97


def bench(base, dev, matrix, step, tokens, rng):
    ctx = bind(base, "ggml_init", P, Init)(Init(8 << 20, None, True))
    buf = None
    try:
        cols, rows = (4096,768) if step else (768,4096)
        nx = 10 if step else 1
        tensor = bind(base, "ggml_new_tensor_3d", P, P, I, L, L, L)
        mm = bind(base, "ggml_mul_mat_id", P, P, P, P, P)
        expand = bind(base, "ggml_build_forward_expand", None, P, P)
        upload = bind(base, "ggml_backend_tensor_set", None, P, P, C.c_size_t, C.c_size_t)
        read = bind(base, "ggml_backend_tensor_get", None, P, P, C.c_size_t, C.c_size_t)
        compute = bind(base, "ggml_backend_graph_compute", I, P, P)
        w = tensor(ctx, gguf.GGMLQuantizationType.TRELLIS2, cols, rows, COUNT)
        x = tensor(ctx, 0, cols, nx, tokens)
        ids = tensor(ctx, 26, 10, tokens, 1)
        graph = bind(base, "ggml_new_graph", P, P)(ctx)
        for _ in range(REPEAT):
            y = mm(ctx, w, x, ids)
            expand(graph, y)
        buf = bind(base, "ggml_backend_alloc_ctx_tensors", P, P, P)(ctx, dev)
        if not buf or not bind(base, "ggml_backend_supports_op", C.c_bool, P, P)(dev, y):
            raise RuntimeError("Unsupported Vulkan graph")
        assert matrix.flags.c_contiguous and matrix.nbytes == COUNT*884736
        upload(w, matrix.ctypes.data, 0, matrix.nbytes)
        out = np.empty((tokens, 10, rows), dtype='f4')
        digest = hashlib.sha256()
        samples = []
        for iteration in range(35):
            values = rng.standard_normal((tokens,nx,cols),dtype='f4')
            slots = np.stack([rng.choice(COUNT,10,replace=False) for _ in range(tokens)]).astype('i4')
            upload(x,values.ctypes.data,0,values.nbytes)
            upload(ids,slots.ctypes.data,0,slots.nbytes)
            start = time.perf_counter_ns()
            if compute(dev,graph) != 0:
                raise RuntimeError("Graph failed")
            dt = (time.perf_counter_ns()-start)/1000/REPEAT
            read(y,out.ctypes.data,0,out.nbytes)
            assert np.isfinite(out).all() and np.any(out)
            digest.update(out)
            if iteration >= 5:
                samples.append(dt)
        return dict(samples_us=samples,median_us=float(np.median(samples)),sha256=digest.hexdigest())
    finally:
        if buf:
            bind(base,"ggml_backend_buffer_free",None,P)(buf)
        bind(base,"ggml_free",None,P)(ctx)


def run(libdir):
    base = C.CDLL(str(libdir/"ggml-base.dll"))
    vk = C.CDLL(str(libdir/"ggml-vulkan.dll"))
    name = C.create_string_buffer(256)
    for i in range(bind(vk, "ggml_backend_vk_get_device_count", I)()):
        bind(vk, "ggml_backend_vk_get_device_description", None, I, P, C.c_size_t)(i,name,len(name))
        if b'RX 9070 XT' in name.value:
            break
    else:
        raise RuntimeError("RX 9070 XT not found")
    dev = bind(vk,"ggml_backend_vk_init",P,C.c_size_t)(i)
    if not dev:
        raise RuntimeError("Vulkan failed")
    try:
        folder = ROOT/"build/trellis2-amd"
        entry = next(r for r in json.loads((folder/"trellis2-index.json").read_bytes()) if r['layer']==7)
        reader = gguf.GGUFReader(folder/entry['file'])
        weights = {t.name:t.data for t in reader.tensors}
        rng = np.random.default_rng(42)
        report = dict(gpu=name.value.decode(),repeat=REPEAT,bank=entry['sha256'],
                      dll=hashlib.sha256((libdir/"ggml-vulkan.dll").read_bytes()).hexdigest())
        for tokens in (1,4):
            for step,label in enumerate(('up','down')):
                matrix = weights[f"blk.4.ffn_{label}_exps.weight"][:COUNT]
                report[f"{label}{tokens}"] = bench(base,dev,matrix,step,tokens,rng)
        return report
    finally:
        bind(base,"ggml_backend_free",None,P)(dev)


if __name__ == "__main__":
    result = run(Path(sys.argv[1]).resolve())
    Path(sys.argv[2]).write_text(json.dumps(result,indent=2))
    print([round(v['median_us'],2) for v in result.values() if isinstance(v,dict)])
