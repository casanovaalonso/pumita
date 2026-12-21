"""Exercise both sides of DSA top-k on GPU, including ties and padding."""
import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from vk_engine import Device, select_keys


def test(dev, n):
    rng = np.random.default_rng(n)
    query = rng.standard_normal((16,256),dtype=np.float32)
    k, v = rng.standard_normal((2,n,256),dtype=np.float32)
    # Exact dot products with many ties so the stable tie break matters.
    iq = rng.integers(-2,3,(4,128)).astype('f')
    ik = rng.integers(-2,3,(n,128)).astype('f')
    iw = np.array([3,-1,2,-2],dtype='f')
    data = np.concatenate([a.ravel() for a in (query,k,v,iq,ik,iw)])
    dev.up[:data.nbytes] = data.tobytes()
    dev.send(0,data.nbytes)
    dst = data.size
    indices = dst+4096
    rows = np.arange(n)
    if n > 2048:
        select_keys(dev, 4096+n*512, 4096+n*512+512, dst-4, indices, n, indices+2048)
        computed = dev.read(indices,2048,'<u4')
        rows = np.argsort(-(np.maximum(ik @ iq.T,0) @ iw),kind='stable')[:2048]
        np.testing.assert_array_equal(computed,rows)
    dev.run('engine_attention',16,1,0,4096,4096+n*256,dst,n,indices)
    output = dev.read(dst,4096).reshape(16,256)
    scores = query.astype('d') @ k[rows].T / 16
    weights = np.exp(scores-scores.max(1,keepdims=True))
    ref = (weights/weights.sum(1,keepdims=True)) @ v[rows]
    np.testing.assert_allclose(output,ref,rtol=2e-5,atol=2e-6)
    print(f'n={n} max_abs={abs(output-ref).max():.3g}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--gpu',default='AMD Radeon RX 9070 XT')
    p.add_argument('--debug',action='store_true')
    p.add_argument('--dll',type=Path)
    args = p.parse_args()
    dev = Device([32<<20],args.gpu,args.debug,args.dll)
    try:
        for n in (1,129,2048,2049,4097,8192):
            test(dev,n)
    finally:
        dev.close()
