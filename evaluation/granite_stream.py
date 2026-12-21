"""Sufficient statistics for fixed-code paired Granite calibration."""
import numpy as np


def windows(ids, lengths, selected, batch):
    if (lengths.shape != selected.shape or int(lengths.sum()) != len(ids)
            or (lengths < 0).any() or batch < 1 or selected.dtype != bool):
        raise ValueError("Invalid document boundaries")
    start = np.cumsum(lengths) - lengths
    # Vectorize complete and partial windows. A document never sees a neighbour.
    n = lengths[selected]
    counts = (n+127)//128
    doc = np.repeat(np.arange(len(n)), counts)
    offset = np.arange(len(doc)) - np.repeat(np.cumsum(counts)-counts, counts)
    positions = start[selected][doc] + 128*offset
    remaining = n[doc]-128*offset
    for i in range(0,len(doc),batch):
        sl = slice(i,i+batch)
        mask = np.arange(128) < remaining[sl,None]
        index = positions[sl,None] + np.arange(128)
        yield np.where(mask, ids[np.where(mask,index,0)], 0).astype(np.int64), mask, doc[sl]


def energy(gram, chosen):
    ids = np.arange(len(chosen))[:,None]*4 + chosen
    return float(sum(g[np.ix_(v,v)].sum() for g,v in zip(gram,ids.T,strict=True)))


def gram_sweep(gram, pairs, joint):
    """Minimize the same paired objective as sweep, using sums of cross-products."""
    rows, width, _ = gram.shape
    experts = width//4
    if (sorted(k for pair in pairs for k in pair) != list(range(experts))
            or gram.shape != (rows,4*experts,4*experts) or not np.isfinite(gram).all()):
        raise ValueError("Invalid Gram matrix or pairs")
    chosen = np.zeros((experts, rows), dtype=np.int64)
    for i,j in pairs:
        rest = np.delete(np.arange(experts), [i,j])
        a,b = np.arange(4)+4*i, np.arange(4)+4*j
        for r,g in enumerate(gram):
            left, right = g[a,a], g[b,b]
            costs = left[:,None]+right[None,:]
            if joint:
                others = 4*rest+chosen[rest,r]
                costs += 2*(g[np.ix_(a,b)] + g[np.ix_(a,others)].sum(1)[:,None]
                            + g[np.ix_(b,others)].sum(1)[None,:])
            chosen[i,r],chosen[j,r] = divmod(int(costs.argmin()),4)
    return chosen, energy(gram, chosen)
