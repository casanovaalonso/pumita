"""Bounded FP64 reduction of paired Caldera score_top=0 log probability dumps."""
from hashlib import sha256
from pathlib import Path

import numpy as np


def normalized(rows, pos, targets):
    if not np.array_equal(rows["pos"], pos) or not np.array_equal(rows["target"], targets):
        raise ValueError("Position or target does not match the forced input")
    lp = rows["lp"].astype(np.float64)
    if not np.isfinite(lp).all() or lp.max() > 5e-5:
        raise ValueError("Invalid log probabilities")
    log_z = np.log(np.exp(lp).sum(axis=1))
    if np.max(np.abs(log_z)) > 5e-5:
        raise ValueError("Unnormalized log probabilities")
    # Correct FP32 rounding of the engine's log partition before KL.
    lp -= log_z[:, None]
    return lp


def compare(reference: Path, candidate: Path, tokens: np.ndarray, *, first=128, vocab=248320, block_rows=16):
    """Compare every vocabulary entry at each source position first..window_size-2."""
    if (tokens.ndim != 2 or not tokens.size or tokens.dtype.kind not in "iu" or block_rows < 1
            or not 0 <= first < tokens.shape[1]-1 or tokens.min() < 0 or tokens.max() >= vocab):
        raise ValueError("Invalid token stream or score range")
    count, width = tokens.shape
    per = width-1-first
    n = count*per
    dtype = np.dtype([("pos", "<i8"), ("target", "<i4"), ("lp", "<f4", (vocab,))])
    if any(path.stat().st_size != n*dtype.itemsize for path in (reference, candidate)):
        raise ValueError("Wrong binary score size")
    sums = np.zeros((count, 4), dtype=np.float64)
    with reference.open("rb") as a, candidate.open("rb") as b:
        for i in range(0, n, block_rows):
            length = min(block_rows, n-i)
            window, position = np.divmod(np.arange(i, i+length), per)
            position += first
            target = tokens[window, position+1]
            p, q = (normalized(np.fromfile(f, dtype=dtype, count=length), position, target) for f in (a, b))
            kl = np.einsum("ij,ij->i", np.exp(p), p-q)
            if np.min(kl) < -1e-10:
                raise ValueError("Negative KL beyond rounding tolerance")
            idx = np.arange(length), target
            np.add.at(sums, window, np.stack((-p[idx], -q[idx], kl, p.argmax(1) == q.argmax(1)), axis=1))
        if a.read(1) or b.read(1):
            raise ValueError("Unexpected trailing score rows")

    def summarize(values):
        return dict(nll_reference=values[0], nll_candidate=values[1],
                    kl_reference_to_candidate=values[2], top1_agreement=values[3])

    mean = sums.sum(axis=0)/n
    return dict(positions=n, first=first, vocab=vocab, window_size=width,
                tokens_sha256=sha256(tokens.astype("<i4").tobytes()).hexdigest(),
                ppl_reference=float(np.exp(mean[0])), ppl_candidate=float(np.exp(mean[1])),
                windows=[summarize(row/per) for row in sums], **summarize(mean))
