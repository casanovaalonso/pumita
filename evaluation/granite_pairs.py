"""One fixed-order sweep over disjoint expert pairs. Inputs are gated errors."""
from itertools import combinations

import numpy as np


def match(active):
    """Greedy descending coactivation, then lexicographic expert IDs."""
    x = active.astype(np.int64)
    counts = x.T @ x
    pairs, used = [], set()
    for i, j in sorted(combinations(range(x.shape[1]), 2), key=lambda p: (-counts[p], p)):
        if i not in used and j not in used:
            pairs.append((i, j))
            used.update((i, j))
    return pairs


def choose(a, b, residual):
    """Score all 16 combinations. Index zero is always the unchanged code."""
    if residual is None:
        cost = (a*a).sum(axis=1)[:, None] + (b*b).sum(axis=1)[None, :]
    else:
        errors = (a[:, None, :] + b[None, :, :]) + residual
        cost = np.einsum("ijt,ijt->ij", errors, errors)
    if cost.shape != (4, 4) or not np.isfinite(cost).all():
        raise ValueError("Invalid pair scores")
    return divmod(int(cost.argmin()), 4)


def sweep(errors, pairs, joint):
    n, rows, _, tokens = errors.shape
    if sorted(x for pair in pairs for x in pair) != list(range(n)):
        raise ValueError("Expected complete disjoint pairs")
    chosen = np.zeros((n, rows), dtype=int)
    current = errors[:, :, 0].copy()
    total = current.sum(axis=0)
    for i, j in pairs:
        for r in range(rows):
            residual = total[r] - current[i, r] - current[j, r]
            a, b = errors[i, r], errors[j, r]
            ia, ib = choose(a, b, residual if joint else None)
            chosen[i, r], chosen[j, r] = ia, ib
            total[r] = residual + a[ia] + b[ib]
            current[i, r], current[j, r] = a[ia], b[ib]
    np.testing.assert_allclose(total, current.sum(axis=0), rtol=1e-10, atol=1e-12)
    return chosen
