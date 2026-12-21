"""Exercise the fork's routed Vulkan matmul, including sparse and partial tiles."""
import ctypes as C
import sys
import hashlib
import json
from pathlib import Path
import numpy as np
from bench_native_formats import ROOT, P, I, Q, gguf, bind, rotate, unpack, native


def bench(libdir, synthetic=False):
    base = C.CDLL(str(libdir/'ggml-base.dll'))
    vk = C.CDLL(str(libdir/'ggml-vulkan.dll'))
    name = C.create_string_buffer(256)
    for i in range(bind(vk, 'ggml_backend_vk_get_device_count', I)()):
        bind(vk, 'ggml_backend_vk_get_device_description', None,I,P,C.c_size_t)(i,name,len(name))
        if b'RX 9070 XT' in name.value:
            break
    else:
        raise RuntimeError('No RX 9070 XT')
    dev = bind(vk,'ggml_backend_vk_init',P,C.c_size_t)(i)
    if not dev:
        raise RuntimeError('Vulkan init')
    try:
        if synthetic:
            inc = ROOT/'trellis2-table.inc'
            if not inc.exists():
                inc = ROOT.parent/'llama.cpp/ggml/src/trellis2-table.inc'
            text = ''.join(inc.read_text().splitlines()[1:]).replace('f','')
            levels = np.array([float(v) for v in text.split(',') if v.strip()],dtype='<f4')
            assert levels.size == 4096
        else:
            folder = ROOT/'build/trellis2-amd'
            entry = next(r for r in json.loads((folder/'trellis2-index.json').read_bytes()) if r['layer']==7)
            reader = gguf.GGUFReader(folder/entry['file'])
            data = {t.name:t.data for t in reader.tensors}
            levels = np.fromfile(ROOT/'results/runs/ldlq4096-x4-v1/layer7/tables.bin','<f4')
        report = dict(dll=hashlib.sha256((libdir/'ggml-vulkan.dll').read_bytes()).hexdigest())
        for label in ('up','down'):
            if synthetic:
                gen = np.random.default_rng(20261220)
                matrix = gen.integers(256,size=(4,49152,18),dtype='u1')
                matrix[:,:,:2] = gen.uniform(.002,.02,(4,49152,1)).astype('<f2').view('u1')
                matrix = matrix.reshape(4,4096 if label=='up' else 768,-1)
            else:
                matrix = data[f'blk.4.ffn_{label}_exps.weight'][:4]
            weights = [unpack(m,levels) for m in matrix]
            rows,cols = weights[0].shape
            rng = np.random.default_rng(42)
            for tokens,experts,slots in [(1,1,1),(16,1,1),(32,1,1),(64,1,1),(33,4,2),(67,4,2)]:
                nx = 1 if label == 'up' else slots
                x = rng.standard_normal((tokens,nx,cols),dtype='f4')
                routes = np.stack([rng.choice(experts,slots,replace=False) for _ in range(tokens)]).astype('i4')
                if slots > 1:
                    routes[::7,1] = -1
                rot = rotate(x.reshape(-1,cols)).reshape(x.shape)
                expected = np.zeros((tokens,slots,rows),'f8')
                for i in range(experts):
                    t,s = np.where(routes == i)
                    expected[t,s] = rot[t,s%nx].astype('f8') @ weights[i].T
                result = native(base,dev,matrix[:experts],Q.TRELLIS2,x,expected,True,routes)
                assert result['relative_l2'] < 5e-4
                report[f'{label}{tokens}'] = result
        return report
    finally:
        bind(base,'ggml_backend_free',None,P)(dev)


if __name__ == '__main__':
    Path(sys.argv[2]).write_text(json.dumps(bench(Path(sys.argv[1]).resolve(), '--synthetic' in sys.argv),indent=2))
