"""Validate routed FP32 inputs supplied by a teacher or an offline fixture."""

import numpy as np


def validate_routes(inputs, ids, spec):
    inputs, ids = np.asarray(inputs), np.asarray(ids)
    if (
        inputs.dtype != np.float32
        or inputs.ndim != 2
        or inputs.shape[1] != spec.width
        or inputs.shape[0] == 0
        or not np.isfinite(inputs).all()
    ):
        raise ValueError("Expected finite float32 captured inputs [tokens,width]")
    if (
        ids.dtype.kind not in "iu"
        or ids.shape != (len(inputs), spec.top_k)
        or ids.min() < 0
        or ids.max() >= spec.experts
    ):
        raise ValueError("Invalid captured teacher expert IDs")
    if (np.diff(np.sort(ids, axis=1), axis=1) == 0).any():
        raise ValueError("Captured teacher routes contain duplicate IDs")
    return inputs, ids
