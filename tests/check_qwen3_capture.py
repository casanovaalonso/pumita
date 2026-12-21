"""Check incremental capture against a full recomputation of the same sequences."""
import tempfile
from pathlib import Path
import numpy as np
import torch
from check_ldlq_gguf import ROOT
from qwen3_calibrate import capture, extra_sequences
from bench_native_formats import rotate


def check():
    ids = torch.arange(64*6*256).reshape(384,256)
    groups = ids.split([192,96,96])
    base = torch.cat([g[:len(g)//2] for g in groups]).numpy()
    fresh = extra_sequences(ids,base)
    assert torch.equal(fresh,torch.cat([g[len(g)//2:] for g in groups]))
    base[0,0] = -1
    try:
        extra_sequences(ids,base)
    except ValueError:
        pass
    else:
        raise AssertionError('Mismatched prefix accepted')
    x = np.random.default_rng(42).standard_normal((700,128),dtype='f4')
    r = rotate(x).astype('f8')
    old = r[:300]
    prev = {'up':torch.tensor(old.T@old,device='cuda',dtype=torch.float32)}
    with tempfile.TemporaryDirectory(dir=ROOT/'build') as d:
        path = Path(d)/'0-up.npy'
        capture(torch.tensor(x[300:500],device='cuda'),0,'up',Path(d),prev,0)
        assert not path.exists()
        capture(torch.tensor(x[500:],device='cuda'),0,'up',Path(d),prev,len(x))
        np.testing.assert_allclose(np.load(path),r.T@r/len(r),atol=2e-6)
    print('Nested calibration and incremental H64 moments passed')


if __name__ == '__main__':
    check()
