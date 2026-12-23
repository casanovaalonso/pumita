"""One signed butterfly extends the existing interleaved H64 to H128.

The HIP encoder already applies A = H64 P D on column inputs. With B
pairing adjacent interleaved groups, F = D B D is its own inverse and
A F is the signed interleaved H128 up to the order of its output rows.
The ordinary decoder needs one extra F on its reconstructed columns.
"""
import numpy as np


def bridge(x):
    n = x.shape[-1]
    if not n or n % 128 or x.dtype != np.float32:
        raise ValueError("Expected float32 and complete 128-channel groups")
    k = np.arange(1, n+1, dtype="uint32")
    neg = ((k*2654435761) ^ (k*k*2246822519)) >> 31
    signs = np.where(neg, -1., 1.).astype("f").reshape(64, 2, n//128)
    cross = signs[:,0] * signs[:,1]
    a, b = np.moveaxis(x.reshape(*x.shape[:-1], 64, 2, n//128), -2, 0)
    out = np.empty(x.shape, dtype="f")
    pairs = out.reshape(*x.shape[:-1], 64, 2, n//128)
    pairs[...,0,:] = (a + cross*b) * np.float32(2**-.5)
    pairs[...,1,:] = (cross*a - b) * np.float32(2**-.5)
    return out


def change_basis(weights, gram):
    """Apply W F and F G F to the original input coordinates."""
    if gram.shape != (*weights.shape[:-2], weights.shape[-1], weights.shape[-1]):
        raise ValueError("Incompatible moment shape")
    return bridge(weights), bridge(bridge(gram).swapaxes(-1,-2)).swapaxes(-1,-2).copy()
