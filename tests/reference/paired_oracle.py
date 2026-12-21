"""Independent, synthetic V05 reference. Run from the repository root.

Uses the protocol seed, NumPy's public random stream and the same order of
strata to make each simulated trial comparable. Count bootstrap multiplicities
instead of gathering rows. Enumerate all sign flips for a population check,
then replay 10,000 random flips for the specified Monte Carlo p-values.
Only the small integer-valued fixtures below are in scope. This cannot verify
external provenance, sample adequacy, power, or the behavior of a real model.
"""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from itertools import combinations, product
import math
import numpy as np


CASES = {
    "superiority": ("approved", None),
    "mixed": ("approved", None),
    "marginal": ("inconclusive", "primary"),
    "adverse": ("rejected", "primary"),
    "ppl": ("rejected", "product"),
    "kl": ("rejected", "product"),
    "domain": ("rejected", "product"),
    "mmlu": ("inconclusive", "product"),
    "gsm8k": ("rejected", "product"),
    "bytes": ("rejected", "product"),
    "tie": ("inconclusive", "secondary"),
    "reverse": ("rejected", "secondary"),
}
DOMAINS = ("code", "math_en", "prose_en", "prose_es")
B = 10_000


def fixture(case):
    if case not in CASES:
        raise ValueError(case)
    roster = dict(text={}, mmlu={}, gsm8k={}, bytes=dict(A0=100, E=101 if case == "bytes" else 100))
    rows = []
    for group, (domain, n) in enumerate(zip(DOMAINS, (2, 3, 4, 5))):
        for i in range(n):
            pos = len(roster["text"])
            key = f"d{pos:02}"
            roster["text"][key] = domain
            # Domain means 70, 90, 110, 130. Equal-domain D mean is 100.
            d = 70 + 20*group + 2*i - (n-1)
            e = d + (7 if case == "adverse" else -8)
            if case == "marginal":
                e = d - 2 + (16*(2*i-1) if group == 0 else 0)
            x = -1 if case == "reverse" or (case == "mixed" and pos == 7) else 1
            scores = dict(BF16=0, D=d, A0=d-12 if case == "kl" else d+15, E=e,
                          C=d+3, RND=d+2*(pos < 11), X=d+x*(pos < 8 and case != "tie"))
            shift = (-2, -1, 1, 2)[group] + (2*i - n + 1)
            if case == "ppl":
                shift = 2
            if case == "domain":
                shift = 5 if group == 0 else -2
            for arm, value in scores.items():
                rows.append(dict(id=key, arm=arm, count=127, kl_sum=value,
                                 candidate_nll_sum=400+i+(shift if arm == "E" else 0)))
    for kind, n in (("mmlu", 10), ("gsm8k", 7)):
        for i in range(n):
            key = f"{kind}{i}"
            roster[kind][key] = ("art" if i < 3 else "physics") if kind == "mmlu" else kind
            status = dict(A0="correct" if i % 2 == 0 else "incorrect",
                          BF16="correct" if i % 3 == 0 else "incorrect",
                          E="incorrect" if i == 3 else "correct")
            if kind == "gsm8k":
                status["E"] = "invalid" if i == 3 else status["E"]
                status["A0"] = "truncated" if i == 1 else status["A0"]
            if kind == case == "gsm8k":
                status.update(A0="correct", E="truncated" if i == 0 else "invalid")
            if kind == case == "mmlu":
                status["E"] = "incorrect" if i == 0 else status["A0"]
            for arm, value in status.items():
                rows.append(dict(id=key, arm=arm, status=value))
    return rows, roster


def project(report, roster):
    """Provide only measured fields to decide, without copying any verdict."""
    def ci(row):
        return {k: row[k] for k in ("point", "lower", "upper")}
    return dict(primary=ci(report["primary"]), product=ci(report["product"]),
                sizes=roster["bytes"], ppl=ci(report["ppl"]),
                domain_ppl={k: ci(v) for k, v in report["domain_ppl"].items()},
                accuracy_pp={k: ci(report[k]["pairs"]["E-A0"]) for k in ("mmlu", "gsm8k")},
                secondary={k: dict(p=v["p"], difference=v["difference"])
                           for k, v in report["secondary"]["pairs"].items()},
                transfer="inconclusive", perm="inconclusive")


def _counts(rng, groups):
    """Row zero is the observed sample. Other rows are per-item frequencies."""
    keys = sorted(groups, key=lambda k: (groups[k], k))
    counts = np.ones((B+1, len(keys)), dtype=np.int64)
    for group in sorted(set(groups.values())):
        positions = [i for i, key in enumerate(keys) if groups[key] == group]
        sample = rng.choice(positions, size=(B, len(positions)))
        for j in positions:
            counts[1:, j] = (sample == j).sum(axis=1)
    return keys, counts


def _bounds(values):
    ordered = np.sort(values[1:])
    def q(p):
        j, remainder = divmod((B-1)*p, 40)
        return float(ordered[j] + remainder/40 * (ordered[j+1]-ordered[j]))
    return dict(point=float(values[0]), lower=q(1), upper=q(39))


def _discordant(outcomes):
    wins, losses = outcomes.count(1), outcomes.count(-1)
    n = wins + losses
    p = sum(math.comb(n, k) for k in range(n+1) if abs(n-2*k) >= abs(wins-losses))
    fraction = Fraction(p, 2**n)
    return dict(wins=wins, losses=losses, mcnemar_p=float(fraction),
                mcnemar_numerator_hex=hex(fraction.numerator),
                mcnemar_denominator_hex=hex(fraction.denominator))


def _holm_closure(raw, key):
    # Closed testing with a Bonferroni local test is equivalent to Holm.
    subsets = (sub for n in range(1, 4) for sub in combinations(raw, n) if key in sub)
    return min(1., max(len(sub)*min(raw[k] for k in sub) for sub in subsets))


def reference(rows, roster):
    by_key = {(r["id"], r["arm"]): r for r in rows}
    rng = np.random.default_rng(20261221)
    docs = roster["text"]
    keys, counts = _counts(rng, docs)
    # 60 is the LCM of 2,3,4,5. All reference sums are exact integers.
    weights = np.array([60 // list(docs.values()).count(docs[k]) for k in keys])
    def vector(arm, field="kl_sum"):
        return np.array([by_key[k, arm][field] for k in keys])
    weighted = counts * weights
    kl_e = weighted @ vector("E")
    delta = vector("E", "candidate_nll_sum") - vector("A0", "candidate_nll_sum")
    expected = dict(seed=20261221, replicates=B, scope="synthetic_only", documents=dict(Counter(docs.values())),
                    primary=_bounds(kl_e / (weighted @ vector("D"))),
                    product=_bounds(kl_e / (weighted @ vector("A0"))),
                    ppl=_bounds(np.exp((weighted @ delta) / (240*127))))
    expected["domain_ppl"] = {
        group: _bounds(np.exp((counts @ (delta * np.array([docs[k] == group for k in keys])))
                              / (n*127)))
        for group, n in zip(DOMAINS, (2, 3, 4, 5))}
    for task in ("mmlu", "gsm8k"):
        ids, freq = _counts(rng, roster[task])
        pairs = {}
        for a, b in (("E", "A0"), ("E", "BF16"), ("A0", "BF16")):
            outcomes = [int(by_key[k, a]["status"] == "correct") -
                        int(by_key[k, b]["status"] == "correct") for k in ids]
            pairs[a+"-"+b] = dict(**_bounds(100 * (freq @ outcomes) / len(ids)),
                                 **_discordant(outcomes))
        counters = {}
        for arm in ("BF16", "A0", "E"):
            totals = Counter(by_key[k, arm]["status"] for k in ids)
            counters[arm] = {s: totals[s] for s in ("correct", "incorrect", "invalid", "truncated")}
        expected[task] = dict(n=len(ids), pairs=pairs, counts=counters,
                              strata=dict(Counter(roster[task].values())))
    signs = rng.choice([-1, 1], size=(B, len(docs)))
    all_flips = np.array(list(product((-1, 1), repeat=len(docs))))
    raw, exact, effects = {}, {}, {}
    for arm in ("C", "RND", "X"):
        label = "D-" + arm
        terms = weights * (vector("D") - vector(arm))
        observed = int(terms.sum())
        effects[label] = observed / (240*127)
        # Compare absolute signed totals, counting ties in both tails.
        def extremes(flips):
            return int(np.count_nonzero(abs((flips * terms).sum(axis=1)) >= abs(observed)))
        raw[label] = (extremes(signs)+1)/(B+1)
        exact[label] = extremes(all_flips)/len(all_flips)
    expected["secondary"] = dict(pairs={
        k: dict(difference=effects[k], p=raw[k], holm_p=_holm_closure(raw, k)) for k in raw})
    return expected, exact


def _match(expected, actual, path):
    if type(actual) is not type(expected):
        raise AssertionError(f"{path}: expected {type(expected).__name__}, got {type(actual).__name__}")
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            raise AssertionError(f"{path}: differing keys {expected.keys() ^ actual.keys()}")
        for k, v in expected.items():
            _match(v, actual[k], f"{path}.{k}")
    elif isinstance(expected, float):
        if not math.isclose(expected, actual, abs_tol=1e-13, rel_tol=1e-13):
            raise AssertionError(f"{path}: {expected} != {actual}")
    elif actual != expected:
        raise AssertionError(f"{path}: {expected} != {actual}")


def check(reference_result, report, decision, case="superiority"):
    """Match hand-specified stage outcomes, including the first stopping point."""
    expected, exact = deepcopy(reference_result)
    # Concordant nonzero terms have two extreme configurations. In "mixed",
    # three additional single flips tie with the observed value in each tail.
    x_tail = {"tie": 1., "mixed": 8/256}.get(case, 2/256)
    _match({"D-C": 2/2**14, "D-RND": 2/2**11, "D-X": x_tail},
           exact, "exact")
    verdict, stop = CASES[case]
    passed = "approved"
    primary = verdict if stop == "primary" else passed
    joint = verdict if stop == "product" else passed
    third = verdict if stop == "secondary" else passed
    guards = dict.fromkeys(("kl", "same_bytes", "ppl", *DOMAINS, "mmlu", "gsm8k"), passed)
    if stop == "product":
        guards[{"bytes": "same_bytes", "domain": "code"}.get(case, case)] = verdict
    secondary = {"D-C": passed, "D-RND": passed, "D-X": third}
    exploratory = stop in ("primary", "product")
    expected.update(product_decision=joint, product_exploratory=stop == "primary", same_bytes=case != "bytes")
    expected["primary"]["decision"] = primary
    expected["product"].update(decision=guards["kl"], exploratory=stop == "primary")
    expected["ppl"]["decision"] = guards["ppl"]
    expected["secondary"].update(decision=third, exploratory=exploratory)
    for pair, status in secondary.items():
        expected["secondary"]["pairs"][pair]["decision"] = status
    for name in DOMAINS:
        expected["domain_ppl"][name]["decision"] = guards[name]
    for name in ("mmlu", "gsm8k"):
        expected[name]["pairs"]["E-A0"]["decision"] = guards[name]
    _match(expected, report, "paired_report")
    _match(dict(scope="development_only", confirmatory=False, sequence=verdict, stopped_at=stop,
                diagnostics=dict(
                    transfer=dict(source="M03", kind="descriptive", value="inconclusive"),
                    perm=dict(source="PERM_development", kind="descriptive", value="inconclusive")),
                primary=dict(decision=primary, exploratory=False),
                product=dict(decision=joint, exploratory=stop == "primary", criteria=guards),
                secondary=dict(decision=third, exploratory=exploratory, criteria=secondary,
                               holm_p={k: v["holm_p"] for k, v in expected["secondary"]["pairs"].items()})),
           decision, "decide")


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from evaluation.decisions import decide
    from evaluation.statistics import paired_report

    for name in CASES:
        rows, roster = fixture(name)
        expected = reference(rows, roster)
        report = paired_report(rows, roster)
        decision = decide(**project(report, roster))
        check(expected, report, decision, name)
        print(json.dumps(dict(case=name, exact_permutation_p=expected[1],
                              paired=report, decisions=decision), allow_nan=False, sort_keys=True))
