"""Joint SwiGLU scale compensation for the packed Ember routed experts."""
import numpy as np
import torch
from torch.nn.functional import silu


def same_teacher(meta, reference):
    """Timing is measured anew when regenerating the same cached targets."""
    keys = ("seed", "ids", "tokens", "weights", "source", "pool", "hidden")
    return all(k in meta and meta[k] == reference[k] for k in keys)


def joint_bmm(xs, expert, pos, capacity, weights, gains):
    """Apply one learnable multiplier per packed output row before route reduction."""
    gate, up, down = weights
    hidden, width = gate.shape[-1], down.shape[-1]
    g, u, d = gains.unsqueeze(1).split((hidden, hidden, width), dim=-1)
    buf = xs.new_zeros(len(gains), capacity, width)
    buf[expert, pos] = xs
    # Gate must be corrected before SiLU. Correcting the product alone cannot
    # compensate for a change in the gate's nonlinear response.
    h = silu(torch.bmm(buf, gate) * g) * (torch.bmm(buf, up) * u)
    return (torch.bmm(h, down) * d)[expert, pos]


def fold_rows(packed, gain, *, high):
    """Change only the little-endian FP16 scale in each 18-byte block in place."""
    if (packed.dtype != np.uint8 or packed.ndim != 2 or not packed.flags.c_contiguous
            or packed.shape[1] % 18 or gain.shape != (len(packed),)
            or not np.isfinite(gain).all() or (gain < .8).any() or (gain > 1.2).any()):
        raise ValueError("Invalid packed rows or gains")
    scales = packed.reshape(len(packed), -1, 18)[:, :, :2].view("<f2")[..., 0]
    with np.errstate(over="ignore", invalid="ignore"):
        new = (scales.astype("f") * gain[:, None]).astype("<f2")
    if (not np.isfinite(new).all() or (not high and (new <= 0).any())
            or ((scales != 0) & (new == 0)).any()):
        raise ValueError("Unrepresentable scale")
    scales[:] = new
