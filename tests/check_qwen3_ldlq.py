"""Check block LDL factors and the exact code reconstruction used for feedback."""
import numpy as np
from bench_native_formats import unpack, rotate as reference
from qwen3_trellis import levels, init_device
from qwen3_ldlq import factor, project, rotate, refit
import torch


def check():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(512,192)).astype('f4')
    gram = x.T@x
    lower,diag = factor(gram)
    l = lower.transpose(0,1).reshape(192,192).cpu().numpy()
    h = gram.astype('f8') + .05*np.trace(gram)/192*np.eye(192)
    inv = np.linalg.inv(l.astype('f8'))
    d = inv @ h @ inv.T
    blocks = np.zeros_like(h)
    for j in range(3):
        sl = slice(j*64,j*64+64)
        blocks[sl,sl] = d[sl,sl]
        np.testing.assert_allclose(l[sl,sl],np.eye(64),atol=2e-6)
        weights = d[sl,sl].diagonal()
        np.testing.assert_allclose(diag[j],weights/weights.mean(),rtol=2e-6)
    np.testing.assert_allclose(l@blocks@l.T,h,atol=.001)
    dev = init_device()
    try:
        table = levels()
        z = rotate(torch.from_numpy(x).to('cuda'))
        np.testing.assert_allclose(z.cpu().numpy(),reference(x),atol=1e-6)
        pieces = []
        for j in range(3):
            data,decoded = project(dev,z[:,j*64:j*64+64],diag[j],torch.from_numpy(table).to('cuda'))
            np.testing.assert_array_equal(unpack(data,table),decoded.cpu().numpy())
            pieces.append(data)
        packed = np.concatenate(pieces,axis=1)
        fitted,ratio = refit(x,packed,torch.from_numpy(h).float().to('cuda'),torch.from_numpy(table).to('cuda'))
        np.testing.assert_array_equal(packed.reshape(-1,18)[:,2:],fitted.reshape(-1,18)[:,2:])
        def loss(data):
            e = reference(x)-unpack(data,table)
            return ((e@h)*e).sum(1)
        assert np.all(loss(fitted)<=loss(packed)+1e-3)
        assert 0 < ratio < 1
        print('Block LDL, H64, feedback and scale refit passed',ratio)
    finally:
        dev.close()


if __name__ == '__main__':
    check()
