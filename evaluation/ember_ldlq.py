"""Route-aware calibration for Ember. Matrices use Ember's [input, output] order."""
import torch


def routed_rows(x, ids, gates, experts):
    flat = ids.flatten()
    order = flat.argsort(stable=True)
    lengths = torch.bincount(flat, minlength=experts).tolist()
    rows = x[order // ids.shape[1]].split(lengths)
    values = gates.flatten()[order].split(lengths)
    return zip(rows, values, strict=True)


def collect(x, ids, gate, up, counts, first, last):
    """Accumulate the input and post-SwiGLU Gram for each selected expert."""
    flat = ids.flatten()
    lengths = torch.bincount(flat, minlength=len(gate))
    counts.add_(lengths)
    ordered = x[flat.argsort(stable=True) // ids.shape[1]]
    for e, rows in enumerate(ordered.split(lengths.tolist())):
        if len(rows):
            h = torch.nn.functional.silu(rows @ gate[e]) * (rows @ up[e])
            first[e].addmm_(rows.T, rows)
            last[e].addmm_(h.T, h)


def output_error(x, gates, original, candidate):
    """Sum gated expert output errors without cross-expert terms."""
    def forward(w):
        return (torch.nn.functional.silu(x @ w[0]) * (x @ w[1])) @ w[2]
    delta = (forward(original) - forward(candidate)) * gates[:, None]
    return delta.square().sum(dtype=torch.float64).item()


def select(gains):
    import numpy as np
    from evaluation.routed_precision import promotions
    # Each expert has the same number of weights. A Q4_0 promotion costs
    # 4.50 - 2.25 bpw. Use integer arithmetic for the 3.01 bpw ceiling.
    limit = len(gains) * (301 - 225) // (450 - 225)
    return promotions(gains, np.arange(len(gains))[:, None], limit).tolist()


def policy(name, shape):
    """Fixed Ember packing policy outside the routed precision search."""
    if name.startswith("engram.tables."):
        return "row4"
    if name.endswith((".ffn.w_gate", ".ffn.w_up", ".ffn.w_down")):
        return "expert"
    if (name.endswith(".weight") and len(shape) == 2 and shape[1] % 32 == 0
            and not name.endswith(".router.weight")):
        return "q8"
    return "raw"
