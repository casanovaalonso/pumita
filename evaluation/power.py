"""V05 pre-lock design scenarios. No data access or confirmatory interface."""
from collections import Counter
from fractions import Fraction
import math
from statistics import NormalDist

import numpy as np

from .statistics import kl_decision


_DOMAINS = {"prose_en", "prose_es", "math_en", "code"}
_MARGINS = {"mmlu": -2, "gsm8k": -3}
_KL_POSITIONS = 127


def historical_example():
    """Illustrative normal approximation only, not a power claim for a model."""
    q = 25/256
    size = 2048
    se = math.sqrt(q/size)
    return dict(scope="historical_assumption_only", discordance=q, n=size,
                true_difference_pp=0, margin_pp=-2, se_pp=100*se,
                detection_n={f"{i}pp": math.ceil((1.96+.84)**2*q/(i/100)**2)
                             for i in (2, 1)},
                noninferiority_probability=NormalDist().cdf(.02/se-1.96))


def _wilson(k, n):
    p = k/n
    z = NormalDist().inv_cdf(.975)
    center = p + z*z/(2*n)
    radius = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))
    denom = 1+z*z/n
    return [0. if k == 0 else (center-radius)/denom,
            1. if k == n else (center+radius)/denom]


def _prepare(kind, pairs, sizes):
    if (kind not in ("kl", "mmlu", "gsm8k") or not isinstance(pairs, dict) or not pairs
            or not isinstance(sizes, dict) or pairs.keys() != sizes.keys()
            or any(not isinstance(g, str) or not g.strip() for g in pairs)
            or any(type(n) is not int or n <= 0 for n in sizes.values())
            or (kind == "kl" and pairs.keys() != _DOMAINS)
            or (kind == "gsm8k" and set(pairs) != {"gsm8k"})):
        raise ValueError("invalid design strata")
    seen, groups, diagnostics, warnings = set(), [], {}, []
    for label in sorted(pairs):
        data = pairs[label]
        if not isinstance(data, dict) or not data:
            raise ValueError("empty stratum")
        counts = Counter()
        differences = []
        for key, pair in data.items():
            if (not isinstance(key, str) or not key.strip() or key in seen
                    or not isinstance(pair, (list, tuple)) or len(pair) != 2):
                raise ValueError("invalid or duplicate pair identity")
            seen.add(key)
            if kind == "kl":
                if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0
                       for x in pair):
                    raise ValueError("invalid raw document KL sum")
                # Retain the common denominator through point and CI estimation.
                counts[tuple(pair)] += 1
            else:
                if any(type(x) is not bool for x in pair):
                    raise ValueError("expected boolean paired correctness")
                counts[(pair[0]-pair[1],)] += 1
            delta = pair[0]-pair[1]
            differences.append(delta/_KL_POSITIONS if kind == "kl" else delta)
        values = sorted(counts)
        n = len(data)
        target = sizes[label]
        groups.append((target, np.array(values, dtype=float),
                       np.array([counts[v]/n for v in values])))
        differences.sort()
        sd = None
        if n > 1:
            # Rounding the mean of repeated non-dyadic values can otherwise
            # manufacture dispersion and suppress the constant-sample warning.
            sd = 0. if differences[0] == differences[-1] else float(np.std(differences, ddof=1))
        info = dict(observed=n, target=target, paired_sd=sd,
                    paired_mean=math.fsum(differences)/n, support=len(values))
        if kind != "kl":
            info["discordant"] = sum(d != 0 for d in differences)
            if info["discordant"] < 10:
                warnings.append(f"{label}: sparse_discordances")
        if n < 30:
            warnings.append(f"{label}: small_empirical_sample")
        if sd is None or sd == 0:
            warnings.append(f"{label}: no_observed_variation_in_difference")
        if target > n:
            warnings.append(f"{label}: extrapolation")
        diagnostics[label] = info
    return groups, diagnostics, warnings


def _trial(groups, rng, bootstrap, kind):
    """Nested stratified bootstrap via multinomial counts of paired outcomes."""
    kl = kind == "kl"
    point = [Fraction(), Fraction()]
    draws = np.zeros((bootstrap, 2 if kl else 1))
    total = 0
    for n, support, probs in groups:
        counts = rng.multinomial(n, probs)
        keep = counts > 0
        values = support[keep]
        counts = counts[keep]
        total += n
        for j in range(values.shape[1]):
            point[j] += sum(Fraction(float(v))*int(c) for v, c in zip(values[:, j], counts)) / (
                n if kl else 1)
        if len(values) == 1:
            draws += values[0] * (1 if kl else n)
            continue
        # Limit the temporary count matrix to 8 MiB or one resample.
        chunk = max(1, min(512, 2**20 // len(values)))
        for i in range(0, bootstrap, chunk):
            samples = rng.multinomial(n, counts/n, size=min(chunk, bootstrap-i))
            sums = np.einsum("ij,jk->ik", samples, values)
            draws[i:i+chunk] += sums / n if kl else sums
    if kl:
        # Equal domain weights cancel in the ratio of the two totals.
        if point[1] == 0 or np.any(draws[:, 1] <= 0):
            return None, None
        ratio = float(point[0]/point[1])
        lower, upper = np.percentile(draws[:, 0]/draws[:, 1], (2.5, 97.5), method="linear")
        decision = kl_decision(ratio, float(lower), float(upper))
        return decision == "approved", ratio <= .98
    lower = np.percentile(100*draws[:, 0]/total, 2.5, method="linear")
    return bool(lower >= _MARGINS[kind]), None


def simulate(kind, pairs, sizes, *, trials, seed=20261221, bootstrap=10_000):
    """Estimate marginal pass probability conditional on the supplied empirical law.

    pairs[stratum][unique_id] = (candidate, comparator), each entry a raw
    kl_sum over 127 positions or boolean correctness. Do not divide inputs by
    127. Only descriptive differences are per token. sizes maps strata to n.
    The seed controls independent outer trials and their inner resampling.
    Undefined ratios are reported separately, never dropped from the denominator.
    """
    if (type(trials) is not int or trials <= 0 or type(seed) is not int or seed < 0
            or type(bootstrap) is not int or bootstrap < 2):
        raise ValueError("invalid trial, seed or bootstrap setting")
    groups, strata, warnings = _prepare(kind, pairs, sizes)
    if bootstrap != 10_000:
        warnings.append("non_protocol_inner_replicates")
    passed = point_passed = undefined = 0
    rng = np.random.default_rng(seed)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        for _ in range(trials):
            ok, point_ok = _trial(groups, rng, bootstrap, kind)
            if ok is None:
                undefined += 1
            else:
                passed += int(ok)
                point_passed += int(bool(point_ok))
    if undefined:
        warnings.append("undefined_denominators")
    return dict(scope="conditional_design_scenario", kind=kind, seed=seed, trials=trials,
                kl_positions=_KL_POSITIONS if kind == "kl" else None,
                bootstrap=bootstrap, v0_bootstrap=bootstrap == 10_000,
                strata=strata, warnings=warnings, margin_pp=_MARGINS.get(kind),
                passed=passed, point_passed=point_passed if kind == "kl" else None,
                undefined=undefined, probability=None if undefined else passed/trials,
                probability_bounds=[passed/trials, (passed+undefined)/trials],
                mc95=[_wilson(passed, trials)[0], _wilson(passed+undefined, trials)[1]])
