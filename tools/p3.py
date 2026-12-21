"""Seeded H64 rotations and orthogonal changes of the shared latent bases."""

import math
import operator

import torch

if __package__:
    from .amd_q2 import rotate as rotate_fixed
else:
    from amd_q2 import rotate as rotate_fixed


_UINT32_MASK = (1 << 32) - 1


def _uint32_seed(seed):
    seed = operator.index(seed)
    if not 0 <= seed <= _UINT32_MASK:
        raise ValueError("seed must fit in uint32")
    return seed


def _extra_bit(j, seed):
    z = (j + ((seed * 0x9E3779B9) & _UINT32_MASK)) & _UINT32_MASK
    z = ((z ^ (z >> 16)) * 0x7FEB352D) & _UINT32_MASK
    z = ((z ^ (z >> 15)) * 0x846CA68B) & _UINT32_MASK
    return (z ^ (z >> 16)) >> 31


def rotate(x, seed=0):
    """Apply the reference H64 rotation with a seeded input sign perturbation."""
    seed = _uint32_seed(seed)
    if seed and x.numel():
        j = torch.arange(1, x.size(1) + 1, device=x.device, dtype=torch.long)
        x = torch.where(_extra_bit(j, seed).bool(), -x, x)
    return rotate_fixed(x)


def inverse(x, seed=0):
    """Undo H64, then undo the interleave and the input signs."""
    seed = _uint32_seed(seed)
    if not x.numel():
        return x
    n = x.size(1)
    y = x.contiguous()
    for k in (1, 2, 4, 8, 16, 32):
        a, b = y.view(-1, 2, k).unbind(1)
        y = torch.stack((a + b, a - b), 1)
    y = y.reshape(len(x), n // 64, 64).transpose(1, 2).reshape_as(x) * 0.125
    j = torch.arange(1, n + 1, device=x.device, dtype=torch.long)
    bit = (((j * 2654435761) ^ (j * j * 2246822519)) >> 31) & 1
    if seed:
        bit ^= _extra_bit(j, seed)
    return torch.where(bit.bool(), -y, y)


def choose(seeds, score):
    """Minimize the calibration score, breaking ties by candidate order."""
    def key(seed):
        value = float(score(seed))
        if not math.isfinite(value):
            raise ValueError(f"non-finite score for seed {seed}")
        return value

    return min((_uint32_seed(seed) for seed in seeds), key=key)


def givens(size, pairs, *, dtype=torch.float64, device=None):
    """Compose pair rotations (i, j, angle in radians) in application order."""
    basis = torch.eye(size, dtype=dtype, device=device)
    for i, j, angle in pairs:
        if i == j or not (0 <= i < size and 0 <= j < size):
            raise ValueError(f"invalid rotation pair ({i}, {j})")
        c, s = math.cos(angle), math.sin(angle)
        left, right = basis[i].clone(), basis[j].clone()
        basis[i] = c * left - s * right
        basis[j] = s * left + c * right
    return basis


def input_basis(down, w1, basis):
    """Return AD and W1 A.T for W1 with optional leading expert dimensions."""
    return basis @ down, w1 @ basis.T


def output_basis(up, gain, w2, basis):
    """Return U diag(gain) B.T, unit gain, and B W2 for all experts."""
    return (up * gain) @ basis.T, torch.ones_like(gain), basis @ w2
