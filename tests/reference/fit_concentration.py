"""Exploratory concentration of gradient energy over the pilot fit prefixes.

Pool squared norms across units before normalizing. Only anonymous summaries
leave the process. Participation is descriptive, not an inference sample size.
"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np


def summarize(g):
    """g[unit, prefix, coordinate] already includes the 1/sqrt(N) factor."""
    g = np.asarray_chkfinite(g, dtype="<f8")
    if g.ndim != 3 or not g.shape[0] or g.shape[1] < 2 or g.shape[2] != 192:
        raise ValueError("Expected aligned gate/up/down gradients")
    with np.errstate(over="ignore"):
        energy = np.sum(g**2, axis=2)
        total = float(energy.sum())
    if not np.isfinite(total) or not np.all(energy.max(axis=1) > 0):
        raise ValueError("Nonfinite energy or unit without a signal")
    p = np.sort(energy.sum(axis=0)/total)
    return dict(energy=total, top_one=float(p[-1]), top_two=float(p[-2:].sum()),
                participation=1/float(p @ p),
                median_unit_top_one=float(np.median(energy.max(axis=1)/energy.sum(axis=1))))


def measure(capture, records, n):
    gradients, layers = [], []
    for unit, record in zip(capture.units, records, strict=True):
        g = np.asarray(capture.matrix(unit, n), dtype="<f8")
        pin = sha256(g.tobytes()).hexdigest()
        if g.shape != (n, 192) or any(record["arms"][a]["gradient_hash"] != pin for a in "BCDE"):
            raise ValueError("Fit gradient differs from the selector input")
        gradients.append(g)
        layers.append(unit.layer)
    g = np.stack(gradients)
    return dict(all=summarize(g), layers={str(k): summarize(g[np.array(layers) == k])
                                          for k in sorted(set(layers))})


def check_cell(pins, seed, n):
    if (pins.seed, pins.n, pins.rank) != (seed, n, 8):
        raise ValueError("Wrong pilot cell")


def main():
    from evaluation.development import load_view
    from evaluation.manifest import write_once
    from evaluation.materialize import read_inputs
    from quant_amd.pilot_capture import SIZES, load_capture

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, choices=SIZES, default=16)
    seeds = (11, 29, 47)
    for s in seeds:
        parser.add_argument(f"--seed-{s}", nargs=3, required=True,
                            metavar=("FIT_DIR", "CAPTURE_DIR", "SUMMARY_SHA256"))
    for name in ("view", "mask", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    view = load_view(args.view)
    results = {}
    masks = set()
    for seed in seeds:
        fit, directory, pin = getattr(args, f"seed_{seed}")
        inputs = read_inputs(Path(fit), pin, args.mask)
        p = inputs.pins
        check_cell(p, seed, args.n)
        masks.add(p.eligible_units_sha256)
        index = inputs.summary["index_sha256"]
        capture = load_capture(view=view, mask=args.mask, mask_sha256=p.eligible_units_sha256,
                               seed=seed, n=p.n, out=Path(directory), index_sha256=index)
        if (capture.prefix_hash(p.n) != p.draws_sha256 or capture.fit_hash(p.n) != p.fit_sha256
                or len(masks) != 1):
            raise ValueError("Unmatched fit or mask")
        results[str(seed)] = dict(summary_sha256=pin, index_sha256=index,
                                  **measure(capture, inputs.records, p.n))
    result = dict(schema="m05-concentration-v1", scope="post_hoc_fit_only",
                  confirmatory=False, n=args.n, rank=8, mask_sha256=masks.pop(), seeds=results)
    print("report_sha256", write_once(args.out, result))


if __name__ == "__main__":
    main()
