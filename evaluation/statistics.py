"""V05 v0 synthetic paired oracles, without authority to open or confirm a test.

paired_report takes an independent roster, not a confirmation lock. See
V05-oracles.md for the projection contract. The caller authenticates model,
input and scoring identities upstream. Missing pairs abort the entire report.
"""
from collections import Counter
from fractions import Fraction
import math
import numpy as np


_REPS = 10_000
_SEED = 20261221
_DOMAINS = ("prose_en", "math_en", "code", "prose_es")
_TEXT = ("BF16", "A0", "E", "D", "C", "RND", "X")
_TASK = _TEXT[:3]
_STATUSES = ("correct", "incorrect", "invalid", "truncated")


def _number(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def kl_decision(point, lower, upper):
    if not all(map(_number, (point, lower, upper))) or lower > upper:
        raise ValueError("invalid KL ratio or interval")
    if point <= .98 and upper < 1:
        return "approved"
    return "rejected" if lower > 1 else "inconclusive"


def mcnemar_exact(wins, losses):
    """Two-sided conditional binomial test. Count outcomes with Python integers."""
    if any(type(x) is not int or x < 0 for x in (wins, losses)):
        raise ValueError("invalid discordance counts")
    n = wins + losses
    mass = term = 1
    for j in range(1, min(wins, losses)+1):
        term = term * (n-j+1) // j
        mass += term
    total = 1 << n
    return Fraction(min(total, 2*mass), total)


def holm(pvalues):
    """Return adjusted p-values in input order."""
    values = list(pvalues)
    if not values or any(not _number(p) or p > 1 for p in values):
        raise ValueError("invalid p-values")
    adjusted = [0.] * len(values)
    previous = 0.
    for rank, i in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        previous = max(previous, min(1., (len(values)-rank)*values[i]))
        adjusted[i] = previous
    return adjusted


def _matrices(rows, lock):
    if not isinstance(lock, dict) or set(lock) != {"text", "mmlu", "gsm8k", "bytes"}:
        raise ValueError("invalid analysis roster")
    sizes = lock["bytes"]
    if (not isinstance(sizes, dict) or set(sizes) != {"E", "A0"} or
            any(type(n) is not int or n <= 0 for n in sizes.values())):
        raise ValueError("invalid byte counts")
    source, pairs = {}, {}
    for kind in ("text", "mmlu", "gsm8k"):
        roster = lock[kind]
        if not isinstance(roster, dict) or not roster:
            raise ValueError("empty roster")
        for key, group in roster.items():
            if (not all(isinstance(s, str) and s.strip() for s in (key, group))
                    or key in source):
                raise ValueError("invalid or duplicate roster ID")
            source[key] = kind
    if set(lock["text"].values()) != set(_DOMAINS) or set(lock["gsm8k"].values()) != {"gsm8k"}:
        raise ValueError("wrong strata")
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("missing row identity")
        key, arm = row["id"], row.get("arm")
        kind = source.get(key)
        if (kind is None or arm not in (_TEXT if kind == "text" else _TASK)
                or (key, arm) in pairs):
            raise ValueError("unexpected or duplicate pair")
        if kind == "text":
            if (set(row) != {"id", "arm", "count", "kl_sum", "candidate_nll_sum"}
                    or type(row["count"]) is not int or row["count"] != 127
                    or not _number(row["kl_sum"]) or not _number(row["candidate_nll_sum"])
                    or (arm == "BF16" and row["kl_sum"] != 0)):
                raise ValueError("invalid document sums")
            # Keep raw sums. The common 127 cancels in ratios of KL means.
            pairs[key, arm] = (float(row["kl_sum"]), float(row["candidate_nll_sum"]))
        else:
            allowed = _STATUSES if kind == "gsm8k" else _STATUSES[:2]
            if set(row) != {"id", "arm", "status"} or row["status"] not in allowed:
                raise ValueError("invalid task result")
            pairs[key, arm] = row["status"]
    matrices = {}
    for kind, arms in (("text", _TEXT), ("mmlu", _TASK), ("gsm8k", _TASK)):
        ids = sorted(lock[kind], key=lambda k: (lock[kind][k], k))
        sizes = Counter(lock[kind][k] for k in ids)
        try:
            matrices[kind] = (np.array([[pairs[k, a] for a in arms] for k in ids]), sizes)
        except KeyError as exc:
            raise ValueError("missing required pair") from exc
    return matrices


def _interval(point, draws):
    if not np.isfinite(point) or not np.isfinite(draws).all():
        raise ValueError("nonfinite statistic")
    low, high = np.percentile(draws, (2.5, 97.5), method="linear")
    return dict(point=float(point), lower=float(low), upper=float(high))


def _resample(values, sizes, rng, equal=False):
    """Use one row index across every arm and metric, within each stratum."""
    shape = values.shape[1:]
    point = np.zeros(shape)
    draws = np.zeros((_REPS, *shape))
    domains = {}
    start = 0
    for group, n in sizes.items():
        block = values[start:start+n]
        start += n
        # Sum task discordances as integers across strata before scaling to pp.
        reduce = np.mean if equal else np.sum
        mean = reduce(block, axis=0)
        point += mean
        sampled = np.empty_like(draws)
        # Bound the largest gather to roughly 8 MiB or one stratum.
        chunk = max(1, min(256, 2**20 // (n * math.prod(shape))))
        for i in range(0, _REPS, chunk):
            idx = rng.integers(n, size=(min(chunk, _REPS-i), n))
            sampled[i:i+chunk] = reduce(block[idx], axis=1)
        draws += sampled
        if equal:
            domains[group] = _ppl(mean, sampled, 1.03, by_point=True)
    if equal:
        return point/len(sizes), draws/len(sizes), domains
    return 100*point/len(values), 100*draws/len(values), domains


def _ppl(mean, draws, margin, *, by_point=False):
    # exp(mean NLL difference), never mean of per-document perplexities.
    with np.errstate(over="raise", under="raise", invalid="raise"):
        r = _interval(np.exp((mean[2, 1]-mean[1, 1])/127),
                      np.exp((draws[:, 2, 1]-draws[:, 1, 1])/127))
    passed = r["point" if by_point else "upper"] <= margin
    r["decision"] = "approved" if passed else (
        "rejected" if r["lower"] > margin else "inconclusive")
    return r


def _task(statuses, sizes, rng, margin):
    correct = (statuses == "correct").astype(float)
    # Resample paired differences directly to avoid subtracting rounded accuracies.
    diffs = correct[:, [2, 2, 1]] - correct[:, [1, 0, 0]]
    mean, draws, _ = _resample(diffs, sizes, rng)
    counts = {a: {s: int((statuses[:, i] == s).sum()) for s in _STATUSES}
              for i, a in enumerate(_TASK)}
    pairs = {}
    for i, name in enumerate(("E-A0", "E-BF16", "A0-BF16")):
        r = _interval(mean[i], draws[:, i])
        wins, losses = int((diffs[:, i] > 0).sum()), int((diffs[:, i] < 0).sum())
        p = mcnemar_exact(wins, losses)
        r.update(wins=wins, losses=losses, mcnemar_p=float(p) or None,
                 mcnemar_numerator_hex=hex(p.numerator),
                 mcnemar_denominator_hex=hex(p.denominator))
        if name == "E-A0":
            r["decision"] = "approved" if r["lower"] >= margin else (
                "rejected" if r["upper"] < margin else "inconclusive")
        pairs[name] = r
    return dict(n=len(statuses), counts=counts, pairs=pairs, strata=dict(sizes))


def _joint(decisions):
    if "rejected" in decisions:
        return "rejected"
    return "approved" if all(d == "approved" for d in decisions) else "inconclusive"


def _integer_kl(values, sizes):
    """Scale all binary64 inputs and domain weights to a common denominator."""
    denominators = [float(x).as_integer_ratio()[1] for x in values[:, :, 0].flat]
    scale = max(denominators) * math.lcm(*sizes.values())
    counts = [n for n in sizes.values() for _ in range(n)]
    weighted = np.empty(values.shape[:2], dtype=object)
    for i, n in enumerate(counts):
        for j, x in enumerate(values[i, :, 0]):
            num, den = float(x).as_integer_ratio()
            weighted[i, j] = num * (scale // (den*n))
    return weighted, scale * len(sizes) * 127


def _secondary(kl, scale, rng):
    # Integer arithmetic keeps tied permutations in the two-sided tail.
    weighted = kl[:, 3:4] - kl[:, 4:]
    if max(np.abs(weighted).sum(axis=0)) < 2**63:
        weighted = weighted.astype(np.int64)
    observed = weighted.sum(axis=0)
    extremes = np.zeros(3, dtype=int)
    chunk = max(1, min(256, 2**20 // (3*len(kl))))
    for i in range(0, _REPS, chunk):
        signs = 2*rng.integers(2, size=(min(chunk, _REPS-i), len(kl))) - 1
        permuted = signs @ weighted
        extremes += (np.abs(permuted) >= np.abs(observed)).sum(axis=0)
    raw = ((1+extremes)/(_REPS+1)).tolist()
    pairs = {}
    for arm, diff, p, adj in zip(_TEXT[4:], observed, raw, holm(raw), strict=True):
        decision = "inconclusive"
        if adj <= .05 and diff != 0:
            decision = "approved" if diff < 0 else "rejected"
        pairs["D-"+arm] = dict(difference=int(diff)/scale, p=p, holm_p=adj, decision=decision)
    return dict(pairs=pairs, decision=_joint([r["decision"] for r in pairs.values()]))


def paired_report(rows, lock):
    """Analyze the complete synthetic roster. No I/O, locking or confirmatory claims."""
    matrices = _matrices(rows, lock)
    rng = np.random.default_rng(_SEED)
    values, sizes = matrices["text"]
    kl, scale = _integer_kl(values, sizes)
    totals = kl.sum(axis=0)
    mean, draws, domains = _resample(values, sizes, rng, equal=True)
    ratios = []
    for j in (3, 1):
        if mean[j, 0] <= 0 or np.any(draws[:, j, 0] <= 0):
            raise ValueError("nonpositive KL denominator")
        r = _interval(totals[2]/totals[j], draws[:, 2, 0]/draws[:, j, 0])
        r["decision"] = kl_decision(**r)
        ratios.append(r)
    primary, product = ratios
    product["exploratory"] = primary["decision"] != "approved"
    ppl = _ppl(mean, draws, 1.01)
    mmlu = _task(*matrices["mmlu"], rng, -2)
    gsm = _task(*matrices["gsm8k"], rng, -3)
    same = lock["bytes"]["E"] == lock["bytes"]["A0"]
    guards = [product, ppl, *domains.values(), mmlu["pairs"]["E-A0"], gsm["pairs"]["E-A0"]]
    joint = _joint([g["decision"] for g in guards]) if same else "rejected"
    secondary = _secondary(kl, scale, rng)
    secondary["exploratory"] = product["exploratory"] or joint != "approved"
    return dict(scope="synthetic_only", seed=_SEED, replicates=_REPS,
                primary=primary, product=product, product_decision=joint,
                product_exploratory=product["exploratory"],
                same_bytes=same, ppl=ppl, domain_ppl=domains, documents=dict(sizes),
                mmlu=mmlu, gsm8k=gsm, secondary=secondary)
