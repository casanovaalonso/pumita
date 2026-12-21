"""FP64 selection over one fixed bank of gate, up and down codes."""

from itertools import product

import numpy as np


_TRIPLES = tuple(product(range(4), repeat=3))


def select(bank, metric) -> tuple[tuple[int, int, int], float, float]:
    """Minimize e.T @ metric @ e / 2 within the bank, returning indices, cost, cross.

    The errors Q - W and metric share the signed H64 coordinates. Cross is
    the sum of the three off-diagonal projection interactions at the winner.
    """
    errors = np.asarray_chkfinite(bank.errors, dtype=np.float64)
    f = np.asarray_chkfinite(metric, dtype=np.float64)
    if errors.shape != (3, 4, 64):
        raise ValueError("expected three blocks with four 64-component errors each")
    # Cross uses one triangle while the joint cost uses both. Require the
    # same coefficients even for metrics much smaller than machine epsilon.
    if f.shape != (192, 192) or not np.array_equal(f, f.T):
        raise ValueError("expected a symmetric 192 by 192 metric")

    # Keep duplicate candidates. argmin takes the first exact tie, starting
    # with (0, 0, 0) and continuing in lexicographic order.
    e = errors[np.arange(3), np.asarray(_TRIPLES)].reshape(64, 192)
    with np.errstate(over="raise", invalid="raise"):
        costs = np.sum((e @ f) * e, axis=1) / 2
        winner = int(costs.argmin())
        x = e[winner].reshape(3, 64)
        blocks = f.reshape(3, 64, 3, 64)
        cross = sum(x[i] @ blocks[i, :, j, :] @ x[j]
                    for i, j in ((0, 1), (0, 2), (1, 2)))
    if not np.isfinite(costs).all() or not np.isfinite(cross):
        raise FloatingPointError("nonfinite cost in candidate bank")
    return _TRIPLES[winner], float(costs[winner]), float(cross)
