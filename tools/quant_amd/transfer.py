"""M03 descriptive transfer curves. No model selection or confirmatory inference."""
import re

import numpy as np

from .curvature import factor


def _validate(fit, dev):
    if len(dev.sample_ids) != 256:
        raise ValueError("Expected 256 independent development documents")
    ids, hashes = set(), set()
    for bank in (fit, dev):
        for d in bank.sample_ids:
            if (not isinstance(d.document_id, str) or not d.document_id.strip()
                    or not isinstance(d.prefix_sha256, str)
                    or not re.fullmatch("[0-9a-f]{64}", d.prefix_sha256)
                    or type(d.position) is not int or not 128 <= d.position <= 254
                    or type(d.label) is not int or d.label < 0
                    or d.weight != 1 / len(bank.sample_ids)):
                raise ValueError("Invalid or unequally weighted draw")
            if d.document_id in ids or d.prefix_sha256 in hashes:
                raise ValueError("Repeated document or prefix within/across banks")
            ids.add(d.document_id)
            hashes.add(d.prefix_sha256)


def _spectrum(g):
    s = np.linalg.svd(g, compute_uv=False)
    rank = int(np.count_nonzero(s > s[0] * max(g.shape) * np.finfo(float).eps))
    vals = np.pad(s**2, (0, 192-len(s)))
    if not np.isfinite(vals).all() or (s[0] and not vals[0]):
        raise FloatingPointError("Spectrum outside FP64 range")
    if not rank:
        status, effective = "no_signal_keep_Q", 0.
    else:
        scaled = vals / vals[0]
        effective = float(scaled.sum()**2 / (scaled @ scaled))
        flat = 1 - scaled[-1] <= len(vals) * np.finfo(float).eps
        status = "flat_keep_diagonal" if flat else "diagnostic_only"
    return dict(n=len(g), spectrum=vals.tolist(), rank=rank, effective_rank=effective, status=status)


def _minimum(g, r):
    b, residual = factor(g, r)
    values, vectors = np.linalg.eigh(b.T @ b + np.diag(residual))
    tol = len(values) * np.finfo(float).eps * values[-1]
    return vectors[:, values <= values[0] + tol]


def _cut(point, r):
    if point["status"] != "diagnostic_only":
        return point["status"]
    if r >= point["rank"]:
        return "rank_reached"
    vals = point["spectrum"]
    if vals[r-1] - vals[r] <= len(vals) * np.finfo(float).eps * vals[0]:
        return "tied_cut_keep_diagonal"
    return "diagnostic_only"


def _angles(a, b):
    cosines = np.linalg.svd(a.T @ b, compute_uv=False)
    return np.arccos(np.clip(cosines, 0, 1)).tolist()


def _energy(g, bases, replicates, seed):
    # G already contains 1/sqrt(N). Average over orthonormal directions.
    energy = np.column_stack([np.mean((g @ basis)**2, axis=1) for basis in bases])
    totals = energy.sum(axis=0)
    result = dict(zip(("low", "random", "perm"), totals.tolist()))
    differences = energy[:, :1] - energy[:, 1:]
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, 2))
    for start in range(0, replicates, 256):
        out = draws[start:start+256]
        idx = rng.integers(len(g), size=(len(out), len(g)))
        out[:] = differences[idx].sum(axis=1)
    intervals = np.quantile(draws, [.025, .975], axis=0)
    for i, name in enumerate(("low_minus_random", "low_minus_perm")):
        result[name] = dict(mean=float(differences[:, i].sum()), ci95=intervals[:, i].tolist())
    return result


def curve(fit, dev, unit, *, sizes=(16, 64, 256, 512), ranks=(8, 16, 32),
          seed=20261221, replicates=10000):
    """Report one unit. Intervals condition on learned subspaces and control draws.

    Inputs are aligned GradientBanks from trusted splits. Cross-checking IDs and
    token hashes here complements, but cannot replace, V01 provenance checks.
    """
    for grid in (sizes, ranks):
        if (not grid or any(type(x) is not int or x <= 0 for x in grid)
                or list(grid) != sorted(set(grid))):
            raise ValueError("Expected increasing positive integers")
    if (sizes[-1] > len(fit.sample_ids) or type(seed) is not int or seed < 0
            or type(replicates) is not int or replicates < 2):
        raise ValueError("Invalid sample count, seed or bootstrap count")
    _validate(fit, dev)
    full, held = fit.matrix(unit), dev.matrix(unit)
    development = _spectrum(held)
    points, previous, reference = [], {}, {}
    signs = np.repeat([1., -1., 1.], 64)[:, None]
    for n in sizes:
        g = full[:n] * np.sqrt(len(full) / n)
        point = _spectrum(g)
        point.update(omitted=[r for r in ranks if r >= point["rank"]], trials=[])
        points.append(point)
        if point["status"] != "diagnostic_only":
            continue
        for r in ranks:
            if r in point["omitted"]:
                continue
            status, dev_status = _cut(point, r), _cut(development, r)
            trial = dict(r=r, status=status, dev_status=dev_status)
            point["trials"].append(trial)
            if status != "diagnostic_only":
                continue
            low = _minimum(g, r)
            previous[n, r] = low
            # Hold the random basis fixed across nested sizes of equal dimension.
            rng = np.random.default_rng([seed, r])
            random, _ = np.linalg.qr(rng.standard_normal(low.shape))
            bases = low, random, signs * low
            trial.update(dimension=low.shape[1],
                         fit=_energy(g, bases, replicates, seed),
                         dev=_energy(held, bases, replicates, seed))
            if dev_status == "diagnostic_only":
                if r not in reference:
                    reference[r] = _minimum(held, r)
                trial.update(angles_dev=_angles(low, reference[r]),
                             dimension_dev=reference[r].shape[1])
            if n % 2 == 0 and (n//2, r) in previous:
                before = previous[n//2, r]
                trial.update(angles_double=_angles(before, low), dimension_before=before.shape[1])
    return dict(development=development, points=points, seed=seed, replicates=replicates,
                perm_signs=[1, -1, 1], control="diagonal")
