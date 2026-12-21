"""CPU FP64 costs for symmetric local curvature matrices."""

import numpy as np


def score(e, F):
    """Local cost for the decoded error Q − W."""
    e = np.asarray_chkfinite(e, dtype=np.float64)
    F = np.asarray_chkfinite(F, dtype=np.float64)
    return float(e @ F @ e / 2)


def delta_score(e, delta, F):
    """Cost after replacing Q by Q + delta, minus the original cost."""
    e = np.asarray_chkfinite(e, dtype=np.float64)
    delta = np.asarray_chkfinite(delta, dtype=np.float64)
    F = np.asarray_chkfinite(F, dtype=np.float64)
    return float((e + delta / 2) @ F @ delta)


def factor(G, rank):
    """Approximate G.T @ G by B.T @ B plus a nonnegative diagonal residual."""
    g = np.asarray_chkfinite(G, dtype=np.float64)
    if g.ndim != 2 or not g.size:
        raise ValueError("expected nonempty gradient matrix")
    if (isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer))
            or not 0 <= rank <= min(g.shape)):
        raise ValueError("rank must be an integer in [0, min(G.shape)]")
    _, s, vt = np.linalg.svd(g, full_matrices=False)
    b = s[:rank, None] * vt[:rank]
    residual = np.sum(g * g, axis=0) - np.sum(b * b, axis=0)
    return b, np.maximum(residual, 0.)
