"""Offline variable-rate residuals over a frozen 2.25 bpw Trellis2 matrix."""
import numpy as np


def layout(groups, bpw):
    if not np.isfinite(bpw) or not 2.25 <= bpw <= 4.5:
        raise ValueError("Use a rate between 2.25 and 4.5")
    if bpw == 2.25:
        return ()
    # Below 3.5 only a fraction of groups have a correction and a scale.
    if bpw < 3.5:
        count = int(np.floor((bpw - 2.25) * groups / 1.25))
        use = np.diff(np.arange(groups + 1, dtype=np.int64) * count // groups) != 0
        return ((1, use),)
    # One extra FP16 scale per group. Spread the two-bit groups evenly.
    high = int(np.floor((bpw - 3.5) * groups))
    two = np.diff(np.arange(groups + 1, dtype=np.int64) * high // groups) != 0
    return ((1, ~two), (2, two))


def encode(residual, bpw):
    """The matrix dimensions and rate are shared by encoder and decoder."""
    if residual.ndim != 2 or not residual.size or residual.shape[1] % 64:
        raise ValueError("Expected complete rows of H64 groups")
    x = np.asarray(residual, dtype=np.float32).reshape(-1, 64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite residual")
    parts = []
    for bits, mask in layout(len(x), bpw):
        v = x[mask]
        if not len(v):
            continue
        a = np.abs(v)
        scale = a.mean(1, keepdims=True)
        if bits == 2:
            scale *= .55
            for _ in range(4):
                outer = a > 2*scale
                scale = ((a + 2*a*outer).sum(1, keepdims=True) /
                         (64 + 8*outer.sum(1, keepdims=True))).astype("f4")
        scale = np.maximum(scale, 2**-24).astype("<f2")
        if not np.isfinite(scale).all():
            raise ValueError("FP16 scale overflow")
        parts += [scale.tobytes(), np.packbits(v < 0, bitorder="little").tobytes()]
        if bits == 2:
            parts.append(np.packbits(a > 2*scale.astype("f4"), bitorder="little").tobytes())
    return b"".join(parts)


def decode(payload, shape, bpw):
    rows, cols = shape
    if min(shape) <= 0 or cols % 64:
        raise ValueError("Invalid shape")
    out = np.zeros((rows * cols // 64, 64), dtype="f4")
    offset = 0
    for bits, mask in layout(len(out), bpw):
        count = int(mask.sum())
        if not count:
            continue
        scale = np.frombuffer(payload, "<f2", count, offset).astype("f4")[:, None]
        if not np.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("Invalid scale")
        offset += 2*count
        planes = np.frombuffer(payload, "u1", bits*8*count, offset)
        signs = np.unpackbits(planes, bitorder="little").reshape(bits, count, 64)
        offset += bits*8*count
        values = scale * (1 - 2.*signs[0])
        if bits == 2:
            values *= 1 + 2*signs[1]
        out[mask] = values
    if offset != len(payload):
        raise ValueError("Trailing data")
    return out.reshape(shape)
