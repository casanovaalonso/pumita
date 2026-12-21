"""Compare the fork's dense Trellis2 operation to an independent CPU decode."""
import ctypes as C
import numpy as np
from bench_native_formats import ROOT, LIB, Q, P, I, bind, native, rotate, unpack


def check():
    lib = ROOT/'bin' if (ROOT/'bin/ggml-vulkan.dll').exists() else LIB
    base = C.CDLL(str(lib/'ggml-base.dll'))
    vk = C.CDLL(str(lib/'ggml-vulkan.dll'))
    dev = bind(vk, 'ggml_backend_vk_init', P, C.c_size_t)(0)
    assert dev
    try:
        table = ROOT/'trellis2-table.inc'
        if not table.is_file():
            table = ROOT.parent/'llama.cpp/ggml/src/trellis2-table.inc'
        levels = np.fromstring(table.read_text().split('\n',1)[1].replace('f','').strip().rstrip(','), sep=',', dtype='<f4')
        assert levels.size == 4096
        rng = np.random.default_rng(42)
        for k in (4096, 12288):
            blocks = rng.integers(256, size=(256,k//64,18), dtype='u1')
            blocks[:,:,:2] = rng.uniform(.002,.04,(256,k//64,1)).astype('<f2').view('u1')
            w = blocks.reshape(256,-1)
            decoded = unpack(w, levels).astype('f8')
            for n in (1,3):
                x = rng.standard_normal((n,k), dtype='f4')
                ref = rotate(x) @ decoded.T
                result = native(base,dev,w,Q.TRELLIS2,x,ref,False)
                assert result['relative_l2'] < 1e-5
    finally:
        bind(base,'ggml_backend_free',None,P)(dev)


if __name__ == '__main__':
    check()
