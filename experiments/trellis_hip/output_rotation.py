"""Benchmark-only, blockwise signed Hadamard transform on output channels.

The forward basis is H128 @ diag(signs). Every aligned group of 128 output
channels uses the same fixed signs, including across experts and projections.
A decoder must apply the inverse after reconstructing the rotated weights.
"""

import numpy as np


_BLOCK = 128
_NORM = np.float32(1 / np.sqrt(_BLOCK))
# Bit i sets the sign of output row i to -1, starting at the low bit.
_SIGN_MASK = 0xD6E8FEB86659FD93A5A3564E27F8862B
_SIGNS = np.array([1 - 2 * ((_SIGN_MASK >> i) & 1) for i in range(_BLOCK)], dtype=np.float32)


def _transform(weights: np.ndarray, *, sign_first: bool) -> np.ndarray:
    if weights.ndim not in (2, 3) or weights.shape[-2] % _BLOCK:
        raise ValueError("Expected trailing [out, in] with out divisible by 128")
    if weights.dtype != np.float32 or not weights.flags.c_contiguous:
        raise ValueError("Expected C-contiguous float32 weights")

    result = weights.copy()
    if result.size == 0:
        return result
    columns = weights.shape[-1]
    blocks = result.reshape(-1, _BLOCK, columns)
    if sign_first:
        blocks *= _SIGNS[:, None]

    for level in range(7):
        half = 1 << level
        groups = blocks.reshape(blocks.shape[0], _BLOCK // (2 * half), 2, half, columns)
        lower = groups[:, :, 0]
        upper = groups[:, :, 1]
        saved = lower.copy()
        np.add(saved, upper, out=lower)
        np.subtract(saved, upper, out=upper)

    blocks *= _NORM
    if not sign_first:
        blocks *= _SIGNS[:, None]
    return result


def rotate(weights: np.ndarray) -> np.ndarray:
    """Apply H128 @ diag(signs) independently to each aligned output block."""
    return _transform(weights, sign_first=True)


def inverse(weights: np.ndarray) -> np.ndarray:
    """Apply diag(signs) @ H128 to restore the original output basis."""
    return _transform(weights, sign_first=False)
