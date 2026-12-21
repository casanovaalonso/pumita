"""V05 v0 decision sequence for explicit development summaries only.

No file access, power assessment, input authentication or confirmation. Project
only point/lower/upper from each required interval and difference/p from each
secondary comparison. Never accept precomputed decisions or adjusted p-values.
"""
import math

from .statistics import _DOMAINS, _REPS, _joint, holm, kl_decision


_SECONDARY = ("D-C", "D-RND", "D-X")
_MARGINS = {"mmlu": -2, "gsm8k": -3}


def _fields(row, names):
    if not isinstance(row, dict) or set(row) != set(names):
        raise ValueError(f"expected exactly {tuple(names)}")


def _finite(x):
    if type(x) not in (int, float) or not math.isfinite(x):
        raise ValueError("expected finite metric")
    return x


def _interval(row):
    _fields(row, ("point", "lower", "upper"))
    point, low, high = (_finite(row[k]) for k in ("point", "lower", "upper"))
    if low > high:
        raise ValueError("reversed interval")
    return point, low, high


def _ppl(row, *, domain):
    point, low, high = _interval(row)
    if min(point, low) <= 0:
        raise ValueError("PPL ratios must be positive")
    if (point <= 1.03 if domain else high <= 1.01):
        return "approved"
    return "rejected" if low > (1.03 if domain else 1.01) else "inconclusive"


def _accuracy(row, margin):
    point, low, high = _interval(row)
    if not (-100 <= point <= 100 and -100 <= low <= high <= 100):
        raise ValueError("expected percentage point differences")
    if low >= margin:
        return "approved"
    return "rejected" if high < margin else "inconclusive"


def _secondary(pairs):
    _fields(pairs, _SECONDARY)
    raw = []
    for key in _SECONDARY:
        pair = pairs[key]
        _fields(pair, ("difference", "p"))
        diff = _finite(pair["difference"])
        p = _finite(pair["p"])
        # A two-sided permutation with observed difference zero counts every draw.
        if (not 0 < p <= 1 or round(p*(_REPS+1))/(_REPS+1) != p
                or (diff == 0 and p != 1)):
            raise ValueError("expected (1 + extremes) / 10001 from a two-sided test")
        raw.append(p)
    adjusted = dict(zip(_SECONDARY, holm(raw), strict=True))
    criteria = {}
    for key, p in adjusted.items():
        if p > .05:
            criteria[key] = "inconclusive"
        else:
            criteria[key] = "approved" if pairs[key]["difference"] < 0 else "rejected"
    return criteria, adjusted


def decide(*, primary, product, sizes, ppl, domain_ppl, accuracy_pp, secondary, transfer, perm):
    """Evaluate the proposed sequence without reading any artifacts.

    primary and product are KL ratios E/D and E/A0. sizes contains E and A0
    integer bytes. ppl and domain_ppl compare E/A0. accuracy_pp compares E−A0.
    All intervals supply point, lower and upper. Secondary effects are D minus
    comparator KL and raw bilateral p. transfer is an independent M03 assessment
    (supported, inconclusive, reversed). perm is a development diagnosis
    (not_reproduced, inconclusive, reproduced). Both are descriptive labels
    supplied by the caller and never enter any decision.

    Missing or malformed metrics invalidate the entire input. Explicitly
    inconclusive evidence stops progression. Results after a stop remain visible
    as exploratory and never override the first non-approved stage.
    """
    _fields(sizes, ("E", "A0"))
    if any(type(n) is not int or n <= 0 for n in sizes.values()):
        raise ValueError("expected positive integer byte counts")
    _fields(domain_ppl, _DOMAINS)
    _fields(accuracy_pp, _MARGINS)
    if (type(transfer) is not str or type(perm) is not str
            or transfer not in ("supported", "inconclusive", "reversed")
            or perm not in ("not_reproduced", "inconclusive", "reproduced")):
        raise ValueError("explicit M03 transfer and PERM diagnostics required")

    first = kl_decision(*_interval(primary))
    guards = {
        "kl": kl_decision(*_interval(product)),
        "same_bytes": "approved" if sizes["E"] == sizes["A0"] else "rejected",
        "ppl": _ppl(ppl, domain=False),
        **{k: _ppl(domain_ppl[k], domain=True) for k in _DOMAINS},
        **{k: _accuracy(accuracy_pp[k], margin) for k, margin in _MARGINS.items()},
    }
    second = _joint(guards.values())
    comparisons, adjusted = _secondary(secondary)
    third = _joint(comparisons.values())
    stages = {"primary": first, "product": second, "secondary": third}
    stop = next((name for name, result in stages.items() if result != "approved"), None)
    return dict(scope="development_only", confirmatory=False, stopped_at=stop,
                sequence=stages.get(stop, "approved"),
                primary=dict(decision=first, exploratory=False),
                product=dict(decision=second, exploratory=first != "approved", criteria=guards),
                secondary=dict(decision=third, exploratory=stop in ("primary", "product"),
                               criteria=comparisons, holm_p=adjusted),
                diagnostics=dict(
                    transfer=dict(source="M03", kind="descriptive", value=transfer),
                    perm=dict(source="PERM_development", kind="descriptive", value=perm)))
