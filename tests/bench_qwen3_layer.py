"""Resident microbenchmark, real Qwen3-8B layer 28, same single-token input."""
import ctypes as C
import json
import os
import numpy as np
from safetensors import safe_open
from bench_native_formats import ROOT, LIB, Q, P, I, bind, native, rotate, unpack, gguf
from qwen3_trellis import encode, encode_q2k, init_device, levels


def measure():
    import torch
    torch.set_num_threads(4)
    base = C.CDLL(str(LIB/'ggml-base.dll'))
    vk = C.CDLL(str(LIB/'ggml-vulkan.dll'))
    dev = bind(vk,'ggml_backend_vk_init',P,C.c_size_t)(0)
    encoder = init_device()
    report = {}
    try:
        index = json.loads((ROOT/'build/Qwen3-8B/model.safetensors.index.json').read_text())
        for proj in ('up','down'):
            key = f'model.layers.28.mlp.{proj}_proj.weight'
            with safe_open(ROOT/'build/Qwen3-8B'/index['weight_map'][key],framework='pt',device='cpu') as sf:
                weight = sf.get_tensor(key).float().numpy()
            rows,cols = weight.shape
            # Exact Q8_1 grid so activation rounding does not obscure kernel error.
            x = np.random.default_rng(42).integers(-127,128,(1,cols)).astype('f4') / 64
            x[:,::32] = 127/64
            table = levels()
            for kind in (Q.F16,Q.Q8_0,Q.Q2_K,Q.TRELLIS2):
                if kind == Q.TRELLIS2:
                    data = encode(encoder,weight)
                elif kind == Q.Q2_K:
                    data = encode_q2k(weight)
                else:
                    data = gguf.quantize(weight,kind)
                expected = np.empty((1,rows),dtype='f4')
                total = err = 0.
                for start in range(0,rows,128):
                    sl = slice(start,start+128)
                    if kind == Q.TRELLIS2:
                        ref = rotate(weight[sl])
                        decoded = unpack(data[sl],table)
                        inp = rotate(x)
                    else:
                        ref = weight[sl]
                        decoded = gguf.dequantize(data[sl],kind)
                        inp = x
                    expected[:,sl] = inp.astype('f8') @ decoded.astype('f8').T
                    total += np.sum(ref**2,dtype='f8')
                    err += np.sum((ref-decoded)**2,dtype='f8')
                item = native(base,dev,data,kind,x,expected,False)
                item['weight_relative_l2'] = float(np.sqrt(err/total))
                report[proj+'/'+kind.name] = item
    finally:
        encoder.close()
        bind(base,'ggml_backend_free',None,P)(dev)
    mode = 'scalar' if 'GGML_VK_TRELLIS2_SCALAR' in os.environ else 'wave'
    (ROOT/f'results/trellis-amd/qwen3-layer28-{mode}.json').write_text(json.dumps(report,indent=2))


if __name__ == '__main__':
    measure()

