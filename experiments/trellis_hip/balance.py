"""Fold reciprocal channel scales into gated expert weights before encoding."""
import numpy as np


def balance(gu, down, raw):
    """Return independent float32 copies of [gate; D up], down D^-1 and D raw D.

    The gate is untouched, so SiLU(gate) * up scales linearly by D. The
    unnormalized second moment of these hidden activations changes on both
    axes. No scale vector needs to be stored or applied during inference.
    """
    if down.ndim != 3:
        raise ValueError("Expected down weights of shape (batch, width, mid)")
    batch, width, mid = down.shape
    if gu.shape != (batch, 2 * mid, width) or raw.shape != (batch, mid, mid):
        raise ValueError("Incompatible gate/up, down and raw moment shapes")

    with np.errstate(over="ignore", invalid="ignore"):
        w, d, gram = (np.array(a, dtype=np.float32, order="C", copy=True)
                      for a in (gu, down, raw))
        up = w[:, mid:]
        # Equal widths cancel in sqrt(RMS(down) / RMS(up)). Accumulate
        # squared norms in float64 without allocating squared weight banks.
        u2 = np.einsum("bmw,bmw->bm", up, up, dtype=np.float64)
        d2 = np.einsum("bwm,bwm->bm", d, d, dtype=np.float64)
        ratio = np.divide(d2, u2, out=np.ones_like(u2), where=(u2 > 0) & (d2 > 0))
        scale = np.clip(np.sqrt(np.sqrt(ratio)), .25, 4.)
        up *= scale[:, :, None]
        d /= scale[:, None, :]
        # One outer product per expert keeps symmetric entries bit-identical.
        for g, s in zip(gram, scale):
            g *= np.outer(s, s)

    if not all(np.isfinite(a).all() for a in (w, d, gram)):
        raise ValueError("Nonfinite expert weights or raw moment after balancing")
    return w, d, gram
