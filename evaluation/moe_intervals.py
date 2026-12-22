"""Paired, domain-stratified document bootstrap for complete MoE score files."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

DOMAINS = ("code", "math_en", "prose_en", "prose_es")
DRAWS = 10_000
SEED = 20261222


def _metrics(point, draws):
    def transform(values):
        teacher, student, kl = values.T
        return dict(teacher_ppl=np.exp(teacher), candidate_ppl=np.exp(student),
                    ppl_ratio=np.exp(student - teacher), kl=kl)
    samples = transform(draws)
    result = {}
    for key, value in transform(point).items():
        lo, hi = np.percentile(samples[key], (2.5, 97.5))
        result[key] = dict(point=float(value), lower=float(lo), upper=float(hi))
    return result


def intervals(rows, per_domain):
    if (per_domain < 1 or len(rows) != per_domain * len(DOMAINS)
            or len({r["doc_id"] for r in rows}) != len(rows)
            or any(r["count"] != 127 for r in rows)):
        raise ValueError("Missing, duplicate or incomplete document")
    rng = np.random.default_rng(SEED)
    groups = {}
    total = np.zeros((DRAWS, 3))
    point = np.zeros(3)
    for domain in DOMAINS:
        group = sorted((r for r in rows if r["domain"] == domain), key=lambda r: r["doc_id"])
        matrix = np.array([[r["teacher_nll_sum"], r["candidate_nll_sum"], r["kl_sum"]]
                           for r in group], dtype=float) / 127
        if len(group) != per_domain or not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError("Unbalanced domains or invalid score")
        draws = np.empty_like(total)
        for start in range(0, DRAWS, 128):
            idx = rng.integers(per_domain, size=(min(128, DRAWS-start), per_domain))
            draws[start:start+128] = matrix[idx].mean(axis=1)
        groups[domain] = _metrics(matrix.mean(axis=0), draws)
        total += draws
        point += matrix.mean(axis=0)
    groups["overall"] = _metrics(point / len(DOMAINS), total / len(DOMAINS))
    return groups


def report(folder, per_domain):
    summary = json.loads((folder / "summary.json").read_bytes())
    raw = (folder / "scores.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != summary["scores_sha256"]:
        raise ValueError("Score file changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    for row in rows:
        for key in ("teacher", "candidate", "vocab"):
            field = "vocab_sha256" if key == "vocab" else key + "_model_sha256"
            if row[field] != summary["sha256"][key]:
                raise ValueError("Inconsistent model or vocabulary")
    groups = intervals(rows, per_domain)
    for name, result in groups["overall"].items():
        key = "mean_kl" if name == "kl" else name
        if not math.isclose(result["point"], summary["metrics"][key], rel_tol=1e-10):
            raise ValueError("Summary mismatch")
    return dict(seed=SEED, draws=DRAWS, documents_per_domain=per_domain,
                method="Paired document bootstrap within each domain, percentile 95% CI",
                scores_sha256=summary["scores_sha256"], results=groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--per-domain", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.folder, args.per_domain), indent=2, allow_nan=False))
