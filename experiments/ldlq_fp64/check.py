"""Run numerical checks separately from the warm timing loop."""
from pathlib import Path
import sys

import numpy as np
from hip_gram import HipGram
from quant_amd.gguf_encoder import _rotate, prepare_gram


def check(path):
    rng = np.random.default_rng(128)
    errors = []
    for width in (64, 128, 576, 1536):
        with HipGram(path, width) as solver:
            for rows in (37, 1024):
                x = rng.normal(size=(rows, width))
                gram = x.T @ x / rows
                for samples in (None, rows):
                    ratio = 0.05 if samples is None else min(1., width / samples)
                    matrix = _rotate(_rotate(gram).T).T
                    matrix.flat[::width+1] += ratio * matrix.diagonal().mean()
                    lower = solver.lower(gram, ratio)
                    assert not np.count_nonzero(np.triu(lower, 1))
                    assert np.all(lower.diagonal() > 0)
                    residual = np.linalg.norm(lower @ lower.T - matrix) / np.linalg.norm(matrix)
                    assert residual < 1e-12
                    errors.append(residual)
                    ref = prepare_gram(gram, samples=samples)
                    got = solver.prepare_gram(gram, samples=samples)
                    for key in vars(ref):
                        np.testing.assert_allclose(getattr(ref, key), getattr(got, key),
                                                   rtol=2e-6, atol=1e-8, equal_nan=False)
            for bad in (np.zeros((width, width)), np.diag([-10.] + [1.]*(width-1))):
                with np.testing.assert_raises(ValueError):
                    solver.prepare_gram(bad)
            solver.prepare_gram(np.eye(width))
        with np.testing.assert_raises(ValueError):
            solver.prepare_gram(np.eye(width))
    print(len(errors), "FP64 checks, maximum relative residual", max(errors))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
