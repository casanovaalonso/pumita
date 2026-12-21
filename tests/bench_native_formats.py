"""Nano layer 7, expert zero. Compare GGML Vulkan ops and isolate Trellis2 unpack cost."""
import ctypes as C
from pathlib import Path
import json
import time
import subprocess
import numpy as np
from check_ldlq_gguf import ROOT, P, I, L, Init, bind, gguf

Q = gguf.GGMLQuantizationType
LIB = ROOT / 'build/amd-fork/bin'
REPEAT = 8


def source(step):
    from safetensors import safe_open
    folder = Path.home() / 'Documents/models/NemoChonk-Nano-95B-A7B-Preview'
    index = json.loads((folder/'consolidated.safetensors.index.json').read_bytes())['weight_map']
    def fetch(k):
        with safe_open(folder/index[k], framework='numpy') as f:
            return f.get_tensor(k)
    key = f'layers.7.experts.0.w{step}.weight'
    packed = fetch(key)
    scales = fetch(key+'_scale')
    codes = np.stack((packed & 15, packed >> 4), axis=-1).reshape(-1,32)
    mx = np.column_stack((scales.ravel(), codes[:,:16] | (codes[:,16:] << 4))).reshape(len(packed),-1)
    dense = gguf.dequantize(mx, Q.MXFP4)
    assert np.isfinite(dense).all()
    return mx, dense


def timed(dispatch, sync):
    samples = []
    for i in range(24):
        t = time.perf_counter_ns()
        dispatch()
        sync()
        dt = (time.perf_counter_ns()-t)/(1000*REPEAT)
        if i >= 4:
            samples.append(dt)
    return dict(median_us=float(np.median(samples)),samples_us=samples)


def native(base, dev, matrix, kind, x, expected, routed, routes=None):
    tokens, cols = x.shape[0], x.shape[-1]
    rows = expected.shape[-1]
    nx = x.shape[1] if x.ndim == 3 else 1
    experts = matrix.shape[0] if matrix.ndim == 3 else 1
    if routed and routes is None:
        routes = np.zeros((tokens,1), dtype='i4')
    ctx = bind(base, "ggml_init", P, Init)(Init(8 << 20, None, True))
    buf = None
    try:
        tensor = bind(base, "ggml_new_tensor_3d", P, P, I, L, L, L)
        mm = bind(base, "ggml_mul_mat", P, P, P, P)
        mid = bind(base, "ggml_mul_mat_id", P, P, P, P, P)
        expand = bind(base, "ggml_build_forward_expand", None, P, P)
        send = bind(base, "ggml_backend_tensor_set", None, P, P, C.c_size_t, C.c_size_t)
        read = bind(base, "ggml_backend_tensor_get", None, P, P, C.c_size_t, C.c_size_t)
        compute = bind(base, "ggml_backend_graph_compute", I, P, P)
        w = tensor(ctx, kind, cols, rows, experts)
        b = tensor(ctx, 0, cols, nx if routed else tokens, tokens if routed else 1)
        if routed:
            ids = tensor(ctx, Q.I32, routes.shape[1], tokens, 1)
        graph = bind(base, "ggml_new_graph", P, P)(ctx)
        for _ in range(REPEAT):
            y = mid(ctx,w,b,ids) if routed else mm(ctx,w,b)
            expand(graph,y)
        buf = bind(base, "ggml_backend_alloc_ctx_tensors", P, P, P)(ctx, dev)
        if not buf or not bind(base, "ggml_backend_supports_op", C.c_bool, P, P)(dev,y):
            raise RuntimeError(f"Vulkan rejected {kind} routed={routed}")
        assert matrix.flags.c_contiguous and matrix.nbytes == bind(base,"ggml_nbytes",C.c_size_t,P)(w)
        send(w,matrix.ctypes.data,0,matrix.nbytes)
        send(b,x.ctypes.data,0,x.nbytes)
        if routed:
            send(ids,routes.ctypes.data,0,routes.nbytes)
        def run():
            if compute(dev,graph):
                raise RuntimeError("Graph failed")
        result = timed(run,lambda:None)
        actual = np.empty(expected.shape,dtype='f4')
        read(y,actual.ctypes.data,0,actual.nbytes)
        if routed and expected.ndim == 3:
            assert not np.any(actual[routes == -1])
        err = float(np.linalg.norm(actual-expected)/np.linalg.norm(expected))
        print(kind.name, routed, tokens, round(result['median_us'],2), err, flush=True)
        assert err < (0.03 if kind == Q.MXFP4 else .005)
        return dict(**result,relative_l2=err)
    finally:
        if buf:
            bind(base,"ggml_backend_buffer_free",None,P)(buf)
        bind(base,"ggml_free",None,P)(ctx)


def rotate(x):
    cols = x.shape[1]
    j = np.arange(1,cols+1,dtype='u4')
    signs = 1.-2.*(((j*2654435761) ^ (j*j*2246822519)) >> 31)
    h = np.array([[1.]])
    for _ in range(6):
        h = np.kron(h, [[1.,1.],[1.,-1.]])
    return ((x*signs).reshape(len(x),64,-1).transpose(0,2,1) @ (h/8)).reshape(x.shape).astype('f4')


def unpack(t, levels):
    blocks = t.reshape(-1,18)
    codes = ((blocks[:,2:,None] >> np.arange(0,8,2,dtype='u1')) & 3).reshape(-1,64)
    states = np.lib.stride_tricks.sliding_window_view(np.pad(codes,((0,0),(5,0))),6,axis=1)
    return (levels[states @ [1024,256,64,16,4,1]] * blocks[:,:2].copy().view('<f2').astype('f4')).reshape(len(t),-1)


def run():
    base = C.CDLL(str(LIB/'ggml-base.dll'))
    vk = C.CDLL(str(LIB/'ggml-vulkan.dll'))
    name = C.create_string_buffer(256)
    for i in range(bind(vk, "ggml_backend_vk_get_device_count", I)()):
        bind(vk, "ggml_backend_vk_get_device_description", None,I,P,C.c_size_t)(i,name,len(name))
        if b'RX 9070 XT' in name.value:
            break
    else:
        raise RuntimeError('No RX 9070 XT')
    dev = bind(vk,'ggml_backend_vk_init',P,C.c_size_t)(i)
    if not dev:
        raise RuntimeError('Vulkan init')
    try:
        folder = ROOT/'build/trellis2-amd'
        entry = next(r for r in json.loads((folder/'trellis2-index.json').read_bytes()) if r['layer']==7)
        reader = gguf.GGUFReader(folder/entry['file'])
        data = {t.name:t.data for t in reader.tensors}
        levels = np.fromfile(ROOT/'results/runs/ldlq4096-x4-v1/layer7/tables.bin','<f4')
        report = {}
        for step,label in enumerate(('up','down'),1):
            t = data[f'blk.4.ffn_{label}_exps.weight'][0]
            mx,dense = source(step)
            half = dense.astype('f2')
            assert np.max(np.abs(half-dense)) <= 2**-25
            weights = unpack(t,levels)
            for tokens in (1,16,64):
                x = np.random.default_rng(42).standard_normal((tokens,dense.shape[1]),dtype='f4')
                ref = x.astype('f8') @ dense.T
                tr = rotate(x).astype('f8') @ weights.T
                trials = [(Q.F16,half,ref,False),(Q.MXFP4,mx,ref,False),
                          (Q.F16,half,ref,True),(Q.MXFP4,mx,ref,True),(Q.TRELLIS2,t,tr,True)]
                for rep in range(4):
                    for kind,matrix,expected,routed in (trials[::-1] if rep in (1,2) else trials):
                        key = f'{label}{tokens}/{kind.name}/{"id" if routed else "dense"}'
                        report.setdefault(key,[]).append(native(base,dev,matrix,kind,x,expected,routed))
        (ROOT/'results/trellis-amd/native.json').write_text(json.dumps(report,indent=2))
    finally:
        bind(base,'ggml_backend_free',None,P)(dev)


def isolated():
    """Swap only the weight reader. Both shaders consume the same rotated inputs."""
    from coop_bench import OUT, compile_trials, Device
    compile_trials()
    shader = (ROOT/'tests/coop_trellis.comp').read_text()
    shader = shader[:shader.index('// Each 18-byte')] + '''
float weight(uint pos) {
    return unpackHalf2x16(w[pos / 2])[pos % 2];
}

''' + shader[shader.index('void main()'):]
    src = OUT/'expanded.comp'
    src.write_text(shader)
    subprocess.run(['glslc','--target-env=vulkan1.3',src,'-o',OUT/'expanded.spv'],check=True)
    subprocess.run(['spirv-val','--target-env','vulkan1.3',OUT/'expanded.spv'],check=True)
    folder = ROOT/'build/trellis2-amd'
    entry = next(r for r in json.loads((folder/'trellis2-index.json').read_bytes()) if r['layer']==7)
    reader = gguf.GGUFReader(folder/entry['file'])
    data = {t.name:t.data for t in reader.tensors}
    levels = np.fromfile(ROOT/'results/runs/ldlq4096-x4-v1/layer7/tables.bin','<f4')
    perm = sum(((np.arange(4096) >> (2*i)) & 3) << (10-2*i) for i in range(6))
    device = Device([8<<20],'AMD Radeon RX 9070 XT',False,OUT/'bin/trial.dll')
    report = {}
    try:
        for label in ('up','down'):
            t = data[f'blk.4.ffn_{label}_exps.weight'][0]
            half = unpack(t,levels).astype('<f2')
            rows,cols = half.shape
            for tokens in (16,64):
                x = rotate(np.random.default_rng(42).standard_normal((tokens,cols),dtype='f4'))
                expected = x.astype('f2').astype('f8') @ half.astype('f8').T
                trials = [('expanded',half),('coop',t),('scalar',t)]
                for rep in range(4):
                    exact = {}
                    for name,m in (trials[::-1] if rep in (1,2) else trials):
                        payload = m.tobytes()+levels[perm].tobytes()+x.tobytes()
                        dst = len(payload)//4
                        assert dst*4+expected.size*4 <= 8<<20
                        device.up[:len(payload)] = payload
                        device.send(0,len(payload))
                        device.flush()
                        tile = 1 if name == 'scalar' else 16
                        def dispatch():
                            for _ in range(REPEAT):
                                device.run(name,rows//tile,tokens//tile,dst-x.size,dst,m.nbytes//4,cols,rows)
                        result = timed(dispatch,device.flush)
                        y = device.read(dst,expected.size).reshape(expected.shape)
                        err = float(np.linalg.norm(y-expected)/np.linalg.norm(expected))
                        assert err < (1e-3 if tile == 1 else 1e-5),err
                        if tile == 16:
                            exact[name] = y
                        report.setdefault(f'{label}{tokens}/{name}',[]).append(dict(**result,relative_l2_half=err))
                    delta = float(np.linalg.norm(exact['expanded']-exact['coop'])/np.linalg.norm(expected))
                    print(label,tokens,rep,'FP16 vs decoded relative L2',delta)
                    report[f'{label}{tokens}/coop'][-1]['vs_expanded_l2'] = delta
                    assert delta < 1e-5
        (ROOT/'results/trellis-amd/isolated.json').write_text(json.dumps(report,indent=2))
    finally:
        device.close()


if __name__ == '__main__':
    run()
    isolated()
