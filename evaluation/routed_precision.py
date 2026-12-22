"""Calibration-only allocation controls for equally sized MoE projections."""
import numpy as np


def frequency_groups(counts):
    """Eight equal octiles, most routed first, breaking ties by expert ID."""
    counts = np.asarray(counts)
    if (counts.ndim != 1 or not counts.size or counts.size % 8
            or counts.dtype.kind not in "iu" or np.any(counts < 0)):
        raise ValueError("Expected nonnegative integer route counts in multiples of eight")
    return np.argsort(~counts, kind="stable").reshape(8, -1)


def promotions(gains, groups, limit):
    """Exact additive selection when each expert costs the same extra bytes."""
    gains = np.asarray(gains, dtype=np.float64)
    groups = np.asarray(groups)
    if (gains.ndim != 1 or not gains.size or not np.isfinite(gains).all()
            or groups.ndim != 2 or groups.dtype.kind not in "iu"
            or not np.array_equal(np.sort(groups.ravel()), np.arange(gains.size))
            or type(limit) is not int or limit < 0):
        raise ValueError("Expected a complete partition, finite gains and an integer budget")
    scores = gains[groups].sum(axis=1)
    order = np.argsort(-scores, kind="stable")[:limit // groups.shape[1]]
    return groups[order[scores[order] > 0]].ravel()
