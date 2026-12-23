"""Check the actual FP64 factor before the packing casts, outside timing."""
import sys
import numpy as np
from hip_encoder import HipEncoder
from qwen3_trellis import levels
from quant_amd.gguf_encoder import _rotate, prepare_gram


def run(dll):
    rng = np.random.default_rng(128)
    worst = 0.
    for n in (64, 128, 576, 1536):
        with HipEncoder(dll, n, 2, levels()) as session:
            for rows in (37, 1024):
                x = rng.standard_normal((rows, n))
                gram = x.T @ x / rows
                for samples in (None, rows):
                    session.prepare_gram(gram, samples=samples)
                    lower = session.read_lower()
                    assert np.all(lower.diagonal() > 0) and not np.triu(lower, 1).any()
                    a = _rotate(_rotate(gram).T).T
                    ratio = .05 if samples is None else min(1., n/samples)
                    a.flat[::n+1] += ratio*a.diagonal().mean()
                    residual = np.linalg.norm(lower @ lower.T - a) / np.linalg.norm(a)
                    assert residual < 1e-12, (n, rows, residual)
                    worst = max(worst, residual)
            # Compare validation decisions at the edge of asymmetric allclose.
            for value in (1.000009, 1.00001000005, 1.00002, np.nan, np.inf):
                a = np.eye(n)*4
                a[0, -1], a[-1, 0] = 1., value
                for g in (a, a.T):
                    try:
                        prepare_gram(g)
                    except ValueError:
                        with np.testing.assert_raises(ValueError):
                            session.prepare_gram(g)
                        with np.testing.assert_raises(RuntimeError):
                            session.read_lower()
                    else:
                        session.prepare_gram(g)
            session.prepare_gram(np.eye(n))
            # A failed direct ABI call must invalidate the previous factor
            # even when the caller bypasses the Python shape checks.
            host = np.eye(n)
            assert session.lib.prepare_encoder(session.handle, host.ctypes.data, .05, n+64)
            with np.testing.assert_raises(RuntimeError):
                session.read_lower()
    print("16 factor checks, max relative residual", worst)


if __name__ == "__main__":
    run(sys.argv[1])
