"""V04. Sample only question projections supplied by the independent custodian.

The caller verifies the test split and historical lock. No dataset or label I/O.
Attach V01 metadata and tokens to returned prompts before the full overlap check.
"""
from collections import defaultdict

from .data import _normalized, task_prompt
from .manifest import digest


def largest_remainder(counts, n):
    """Integer Hamilton quotas, with lexicographic ties on subject identifiers."""
    if (type(n) is not int or n <= 0 or not counts or
            any(not isinstance(k, str) or not k or type(v) is not int or v < 0
                for k, v in counts.items())):
        raise ValueError("invalid quotas")
    total = sum(counts.values())
    if total < n:
        raise ValueError("insufficient independent problems")
    amounts = {key: divmod(n * count, total) for key, count in counts.items()}
    quota = {k: base for k, (base, _) in amounts.items()}
    order = sorted(counts, key=lambda k: (-amounts[k][1], k))
    for k in order[:n-sum(quota.values())]:
        quota[k] += 1
    return quota


def _keys(row):
    return [(field, _normalized(row[field])) for field in ("id", "origin", "question")
            if field in row]


def _exclusions(history, domain):
    blocked = set()
    old = []
    for row in history:
        keys = _keys(row)
        if not keys:
            raise ValueError("exclusion lacks identity")
        blocked.update(keys)
        if row.get("category") == "mmlu256":
            old.append(dict(keys))
    if domain == "mmlu":
        if len(old) != 256 or any(len({r.get(field) for r in old if r.get(field)}) != 256
                                  for field in ("id", "origin", "question")):
            raise ValueError("need 256 distinct historical MMLU identities and questions")
    return blocked


def _problems(rows, blocked, domain):
    """Join transitively on ID, problem of origin or normalized question before sampling."""
    fields = {"id", "origin", "question"}
    if domain == "mmlu":
        fields.update(("choices", "subject"))
    records, edges = [], defaultdict(list)
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or row.keys() != fields:
            raise ValueError("expected question-only projection")
        record = dict(row, domain=domain)
        if domain == "mmlu" and isinstance(record["choices"], list):
            record["choices"] = record["choices"].copy()
        record["text"] = task_prompt(record)
        keys = _keys(record)
        if keys[0] in edges:
            raise ValueError("ambiguous candidate ID")
        records.append((record, keys))
        for key in keys:
            edges[key].append(i)

    for _, keys in records:
        if keys[0] not in edges:
            continue
        pending = keys.copy()
        excluded = False
        members = set()
        while pending:
            key = pending.pop()
            excluded |= key in blocked
            for i in edges.pop(key, ()):
                if i not in members:
                    members.add(i)
                    pending.extend(records[i][1])
        if not excluded:
            if domain == "mmlu" and len({records[i][0]["subject"] for i in members}) != 1:
                raise ValueError("ambiguous MMLU subject for problem group")
            yield min((records[i][0] for i in members), key=digest)


def _sample(rows, history, seed, n, domain, minimum):
    if type(seed) is not int or type(n) is not int or n < minimum:
        raise ValueError("invalid seed or sample size")
    groups = defaultdict(list)
    for problem in _problems(rows, _exclusions(history, domain), domain):
        groups[problem.get("subject", domain)].append(problem)
    if domain == "mmlu" and len(groups) != 57:
        raise ValueError("expected 57 eligible MMLU subjects")
    quotas = largest_remainder({k: len(v) for k, v in groups.items()}, n)
    if domain == "mmlu" and min(quotas.values()) == 0:
        raise ValueError("Hamilton assigned zero quota to an MMLU subject")
    result = []
    for subject in sorted(groups):
        ranked = sorted(groups[subject], key=lambda r: digest([domain, seed, subject, r["id"]]))
        result.extend(ranked[:quotas[subject]])
    return result


def sample_mmlu(rows, history, seed, n=2048):
    """Input fields: id, origin, question, subject, choices. History includes V01 mmlu256."""
    return _sample(rows, history, seed, n, "mmlu", 2048)


def sample_gsm8k(rows, history, seed, n=1024):
    """Use main test problem IDs, origins and questions. Supply all local exclusions."""
    return _sample(rows, history, seed, n, "gsm8k", 1024)
