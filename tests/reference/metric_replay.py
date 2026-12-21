"""M05 CPU cost replay from frozen fit banks, without searching or running a model.

For each triple, require |observed-reference| <= 1e-10 |reference| +
64 eps64 ||G||_F² ||e||². The relative term covers differences in the
eigensolver and dense reductions; the energy term allows roundoff near
cancellation. These fixed diagnostic tolerances are not a spectral-gap proof.
A tiny gap or an exact tie at the truncation boundary warrants manual review.
"""

import argparse
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np


TRIPLES = np.array(list(product(range(4), repeat=3)))
RTOL = 1e-10
FLOOR = 64 * np.finfo(np.float64).eps


def _triples(blocks):
    return blocks[np.arange(3), TRIPLES]  # 64 combinations x 3 blocks x width


def recompute(g, rank, direct, predictive):
    """Use the N x N sample Gram and explicit orthogonal residuals, not an SVD of G."""
    g = np.asarray_chkfinite(g, dtype="<f8")
    if (g.ndim != 2 or g.shape[1] != 192 or not 0 < rank < len(g)
            or direct.shape != (3, 4, 64) or predictive.shape != direct.shape):
        raise ValueError("Invalid sample matrix, rank or error bank")
    eigen, vectors = np.linalg.eigh(g @ g.T)
    if eigen[-rank] <= 0:
        raise ValueError("No signal at requested rank")
    u = vectors[:, -rank:]
    kept = u.T @ g
    tail = g - u @ kept
    diagonal = np.sum(tail**2, axis=0).reshape(3, 64)

    def evaluate(errors, full=False):
        e = _triples(np.asarray_chkfinite(errors, dtype="<f8"))
        matrix = g if full else kept
        # Each projection contributes a vector in sample (or retained) space.
        y = np.einsum("njk,tjk->tjn", matrix.reshape(len(matrix), 3, 64), e)
        within = np.sum(y*y, axis=(1, 2))
        if full:
            return within/2
        residual = np.sum(diagonal * e**2, axis=(1, 2))
        joint = np.sum(y.sum(axis=1)**2, axis=1)
        return (within+residual)/2, (joint+residual)/2

    scores = dict(B=evaluate(direct, True), C=evaluate(direct)[0])
    scores["D"], scores["E"] = evaluate(predictive)
    return scores, dict(retained=float(np.sum(kept**2)), discarded=float(np.sum(tail**2)),
                        relative_gap=float((eigen[-rank]-eigen[-rank-1])/eigen[-1]))


def margin(costs, codes):
    """Gap to the best different 54-byte payload; no competitor means undefined."""
    payloads = _triples(codes)
    winner = int(np.argmin(costs))
    distinct = np.any(payloads != payloads[winner], axis=(1, 2))
    if not distinct.any():
        return None
    return float(np.min(np.asarray(costs)[distinct]) - costs[winner])


def bound(b, c, codes):
    gap = margin(b, codes)
    shift = float(np.max(np.abs(np.subtract(b, c))))
    return dict(margin_b=gap, max_shift=shift, sufficient=gap is not None and gap > 2*shift)


def compare(values, recorded, winner, codes, g, errors):
    recorded = np.asarray_chkfinite(recorded, dtype=np.float64)
    if recorded.shape != (64,) or not np.isfinite(values).all():
        raise ValueError("Incomplete or nonfinite costs")
    delta = np.abs(values-recorded)
    scale = np.sum(g**2) * np.sum(_triples(errors)**2, axis=(1, 2))
    tol = RTOL*np.abs(values) + FLOOR*scale
    ix = int(np.argmin(values))
    payloads = _triples(codes)
    return dict(max_abs=float(delta.max()),
                max_fraction_tolerance=float(np.max(delta / np.maximum(tol, np.finfo(float).tiny))),
                bad_costs=np.flatnonzero(delta > tol).tolist(), winner=ix,
                same_index=ix == winner, same_payload=np.array_equal(payloads[ix], payloads[winner]),
                distinct_margin=margin(values, codes))


def decode_errors(candidate, codes, expected_hash):
    import torch
    from quant_amd.candidates import h64
    from quant_amd.model import decode_blocks, reverse_pairs

    if (not np.array_equal(codes[:, 0], candidate.original)
            or np.any(codes[:, :, :2] != codes[:, :1, :2])):
        raise ValueError("Changed A0 block or scale")
    weights = np.stack([h64(row).reshape(-1, 64)[block]
                        for row, block in zip(candidate.rows, candidate.blocks, strict=True)])
    q = decode_blocks(torch.from_numpy(codes.copy()), torch.from_numpy(candidate.table), reverse_pairs("cpu"))
    errors = q.numpy().reshape(3, 4, 64) - weights[:, None]
    if sha256(codes.tobytes()+errors.tobytes()).hexdigest() != expected_hash:
        raise ValueError("Decoded bank hash mismatch")
    return errors


def replay_unit(candidate, g, record):
    banks, errors = {}, {}
    arms = record["arms"]
    gradient_hash = sha256(g.astype("<f8").tobytes()).hexdigest()
    for family, pair in (("direct", "BC"), ("predictive", "DE")):
        raw = bytes.fromhex(record["families"][family]["codes_hex"])
        codes = np.frombuffer(raw, "u1").reshape(3, 4, 18)
        pin = arms[pair[0]]["bank_hash"]
        err = decode_errors(candidate, codes, pin)
        for arm in pair:
            if arms[arm]["bank_hash"] != pin or arms[arm]["gradient_hash"] != gradient_hash:
                raise ValueError("Unmatched banks or gradients")
            banks[arm], errors[arm] = codes, err
    scores, energy = recompute(g, candidate.rank, errors["B"], errors["D"])
    recorded = {a: np.asarray(arms[a]["costs"]) for a in scores}
    checks = {}
    for a, costs in scores.items():
        winner = int(np.ravel_multi_index(arms[a]["indices"], (4, 4, 4)))
        checks[a] = compare(costs, recorded[a], winner, banks[a], g, errors[a])
    b, c = (checks[a]["winner"] for a in "BC")
    payloads = _triples(banks["B"])
    return dict(energy=energy, arms=checks, recorded_bound=bound(recorded["B"], recorded["C"], banks["B"]),
                replay_bound=bound(scores["B"], scores["C"], banks["B"]),
                different_bc_costs=int(np.count_nonzero(recorded["B"] != recorded["C"])),
                same_bc_payload=np.array_equal(payloads[b], payloads[c]))


def aggregate(rows):
    arms = {}
    for arm in "BCDE":
        data = [u["arms"][arm] for u in rows]
        arms[arm] = dict(costs=64*len(data), max_abs=max(x["max_abs"] for x in data),
                         max_fraction_tolerance=max(x["max_fraction_tolerance"] for x in data),
                         bad_costs=sum(len(x["bad_costs"]) for x in data),
                         index_mismatches=sum(not x["same_index"] for x in data),
                         payload_mismatches=sum(not x["same_payload"] for x in data))
    kept = sum(u["energy"]["retained"] for u in rows)
    tail = sum(u["energy"]["discarded"] for u in rows)
    return dict(units=len(rows), retained=kept, discarded=tail, fraction_retained=kept/(kept+tail),
                same_bc_payload=sum(u["same_bc_payload"] for u in rows),
                different_bc_costs=sum(u["different_bc_costs"] for u in rows),
                sufficient_recorded=sum(u["recorded_bound"]["sufficient"] for u in rows),
                sufficient_replay=sum(u["replay_bound"]["sufficient"] for u in rows), arms=arms)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fit", "mask", "capture", "view", "teacher", "parent", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--summary-sha256", required=True)
    a = parser.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)

    from evaluation.development import load_view
    from evaluation.materialize import read_inputs
    from evaluation.manifest import write_once
    from quant_amd.pilot_capture import load_capture
    from quant_amd.pilot_weights import extract, open_models

    inputs = read_inputs(a.fit, a.summary_sha256, a.mask)
    p = inputs.pins
    summary = inputs.summary
    capture = load_capture(view=load_view(a.view), mask=a.mask, mask_sha256=p.eligible_units_sha256,
                           seed=p.seed, n=p.n, out=a.capture, index_sha256=summary["index_sha256"])
    if capture.prefix_hash(p.n) != p.draws_sha256 or capture.fit_hash(p.n) != p.fit_sha256:
        raise ValueError("Wrong fit draws")
    teacher, parent = open_models(a.teacher, a.parent)
    rows = []
    for unit, record in zip(capture.units, inputs.records, strict=True):
        g = capture.matrix(unit, p.n)
        candidate = extract(teacher.tensors, parent.tensors, unit, g, parent.table.numpy(), p.rank)
        rows.append(replay_unit(candidate, g, record))
    totals = aggregate(rows)
    pins = {k: summary[k] for k in ("pins", "records_sha256", "audit_sha256", "index_sha256", "view_sha256")}
    result = dict(summary_sha256=a.summary_sha256, inputs=pins, totals=totals, units_in_mask_order=rows,
                  rtol=RTOL, energy_floor=FLOOR, scope="Frozen fit replay only. Shared H64 and decoder. "
                  "No search, inference or independent validation of data or model quality.")
    print("report_sha256", write_once(a.out, result), totals)
    if any(v[k] for v in totals["arms"].values() for k in ("bad_costs", "index_mismatches", "payload_mismatches")):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
