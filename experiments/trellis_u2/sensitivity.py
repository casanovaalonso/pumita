"""Fit three fixed expert quotas using calibration data only."""

import numpy as np


def assign(cost, mixed=96, full=32):
    # states are counts of down-only and full Q4 assignments to the first i experts.
    n = len(cost)
    assert cost.shape == (n, 3) and np.isfinite(cost).all() and mixed + full <= n
    d = np.full((mixed + 1, full + 1), np.inf)
    d[0, 0] = 0
    trace = []
    for row in cost:
        tmp = np.full((3, *d.shape), np.inf)
        tmp[0] = d + row[0]
        tmp[1, 1:] = d[:-1] + row[1]
        tmp[2, :, 1:] = d[:, :-1] + row[2]
        trace.append(tmp.argmin(0).astype("i1"))
        d = tmp.min(0)
    a, b = mixed, full
    picks = np.empty(n, dtype="i4")
    for j in range(n - 1, -1, -1):
        k = trace[j][a, b]
        picks[j] = k
        a -= int(k == 1)
        b -= int(k == 2)
    assert a == b == 0 and np.isclose(cost[np.arange(n), picks].sum(), d[-1, -1])
    return picks


def n2(z):
    return np.einsum("ij,ij->i", z, z, dtype="d")


def influence(y):
    # Limit one token to 4x the median routed energy inside its own window.
    v = n2(y.sum(axis=1)).reshape(-1, 256)
    assert np.isfinite(v).all() and (v > 0).all()
    adjusted = np.minimum(v, 4 * np.median(v, axis=1, keepdims=True))
    w = adjusted / adjusted.sum(1, keepdims=True) / v
    assert np.allclose((w * v).sum(1), 1)
    return w.flatten()


def choose(cost, old, top):
    pinned = top > 0.01
    changed = np.array(old, copy=True)
    left = np.array([128, 96, 32]) - np.bincount(changed[pinned], minlength=3)
    changed[~pinned] = assign(cost[~pinned], int(left[1]), int(left[2]))
    assert np.bincount(changed).tolist() == [128, 96, 32]
    return changed


def fit(idx, teacher, published, pubdown, full):
    """Inputs are router IDs [N,8] and router-weighted outputs [N,8,2048]."""
    m = dict(teacher=teacher, published=published, pubdown=pubdown, full=full)
    if (
        idx.shape != (len(teacher), 8)
        or len(idx) % 256
        or not len(idx)
        or idx.min() < 0
        or idx.max() >= 256
    ):
        raise ValueError("Expected complete calibration windows and valid expert IDs")
    if any(v.shape != (*idx.shape, 2048) for v in m.values()):
        raise ValueError("Wrong expert output shape")
    cost = np.zeros((256, 3), "d")
    classic = np.zeros_like(cost)
    for i in range(0, len(idx), 256):
        sl = slice(i, i + 256)
        y = m["teacher"][sl].astype("d")
        a = influence(y)
        for t, k in enumerate(("published", "pubdown", "full")):
            diff = m[k][sl] - y
            loss = np.einsum("brw,brw->br", diff, diff)
            np.add.at(cost[:, t], idx[sl], loss * a[:, None])
            np.add.at(classic[:, t], idx[sl], loss)

    energies = np.einsum("brw,brw->br", teacher, teacher, dtype="d")
    top = np.zeros(256)
    np.maximum.at(top, idx, energies / energies.sum())
    old = assign(classic)
    return old, assign(cost), choose(cost, old, top)
