"""Verify and summarize a complete development paired_windows --include-a0 run."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re

import numpy as np

from . import windows as w
from .development import catalog
from .manifest import digest, file_digest, write_once
from .score import _ppl_metrics
from .statistics import _interval


# Independent v0 reference pins and the vocabulary pin used by windows._reader.
BF16 = "2b7fc0362396a31971f733ed7798e677116deccb60b3329c21a0f623878e73ef"
A0 = "62d62dcbfe12522c094c1e0c07e04936b92e4b56666ce730171c42c00c4bc408"
VOCAB = "fd0394f3a40b785162a369873e95f065f82b6150ed95ffdb393f37986762a35d"
LAYERS = dict(bf16=34, d=37, e=37, a0=37)
INPUTS = {*LAYERS, "reader", "tokenizer", "source_lock", "ggml.dll", "llama.dll",
          "ggml-base.dll", "ggml-cpu.dll", "ggml-vulkan.dll"}
PAIRS = {"bf16_to_"+a: a for a in ("d", "e", "a0")}
ARMS = ("bf16", "a0", "e", "d")
REPS, SEED = 10_000, 20261221


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "invalid SHA-256")
    return value


def _read(path, expected):
    _require(not path.is_symlink() and path.is_file(), "missing or linked run file")
    raw = path.read_bytes()
    _require(sha256(raw).hexdigest() == _sha(expected), "run file hash mismatch")
    return raw


def _unique(items):
    result = dict(items)
    _require(len(result) == len(items), "duplicate JSON key")
    return result


def _load(path, expected):
    obj = json.loads(_read(path, expected), object_pairs_hook=_unique)
    _require(isinstance(obj, dict), "expected JSON object")
    return obj


def _reader(runtime, study):
    hashes = runtime["input_hashes"]
    _require(set(hashes) == INPUTS and all(_sha(x) for x in hashes.values()), "reader inputs")
    _require(hashes["bf16"] == BF16 and hashes["a0"] == A0 and hashes["tokenizer"] == w.TOKENIZER
             and runtime["vocab_sha256"] == VOCAB, "untrusted model or vocabulary")
    pins = {k: hashes[k] for k in ("d", "e")}
    expected = dict(split="dev", confirmatory=False, budget_equality="not_assessed",
                    candidate_pins=pins, identical_candidates=pins["d"] == pins["e"],
                    include_a0=True, documents=256, layers=LAYERS)
    _require(digest(study) == digest(expected) == digest(runtime["study"]), "wrong study")
    _require(runtime["split"] == "dev" and runtime["diagnostic"] is False
             and digest(runtime["rows"]) == digest(w.ROWS)
             and type(runtime["batch"]) is int and 4 <= runtime["batch"] <= 16,
             "expected full development run")
    lock = catalog()
    _require(lock.get("status") == "approved_for_evaluation"
             and _sha(runtime["view_sha256"]) == lock.get("approved_view_sha256"),
             "unapproved development view")
    return w.Reader({}, hashes, runtime["device"], runtime["identity"], 151936, VOCAB, {})


def _manifests(folder, chunk, runtime_sha, reader, n):
    _require(set(chunk["manifests"]) == set(LAYERS), "missing or extra arm")
    batches, batch_ids = {}, set()
    for arm, depth in LAYERS.items():
        m = _load(folder/f"{arm}.json", chunk["manifests"][arm])
        _require(m["runtime_sha256"] == runtime_sha and len(m["records"]) == n,
                 "inconsistent batch")
        batch_ids.add(_sha(m["ids_sha256"]))
        log = _read(folder/f"{arm}.log", m["log_sha256"]).decode("utf-8", "replace")
        configs = w._configs(log.replace("\r\n", "\n").replace("\r", "\n"), reader, depth, n)
        for row, config in zip(m["records"], configs, strict=True):
            _require(digest(row["config"]) == digest(config)
                     and row["ids_sha256"] == config["ids_sha256"]
                     and row["logits_sha256"] == config["logits_sha256"]
                     and row["model_sha256"] == reader.hashes[arm]
                     and digest(row["rows"]) == digest(w.ROWS)
                     and row["vocab_size"] == reader.size and row["vocab_sha256"] == VOCAB,
                     "manifest, model or trace mismatch")
        batches[arm] = m["records"]
    _require(len(batch_ids) == 1, "batch input disagreement")
    return batches


def _observations(folder, chunk, batches, start, n):
    pairs = _load(folder/"records.json", chunk["records_sha256"])
    _require(set(pairs) == set(PAIRS) and all(len(v) == n for v in pairs.values()),
             "incomplete record set")
    for i in range(n):
        teacher = batches["bf16"][i]
        doc, ids = teacher["doc_id"], teacher["ids_sha256"]
        _require(isinstance(doc, str) and doc.strip(), "empty document ID")
        records = {}
        for key, arm in PAIRS.items():
            r, candidate = pairs[key][i], batches[arm][i]
            _require(r["doc_id"] == candidate["doc_id"] == doc
                     and r["domain"] == w.DOMAINS[(start+i) % 4]
                     and r["ids_sha256"] == candidate["ids_sha256"] == ids
                     and r["vocab_size"] == 151936 and r["vocab_sha256"] == VOCAB
                     and r["teacher_model_sha256"] == BF16
                     and r["candidate_model_sha256"] == candidate["model_sha256"]
                     and r["teacher_logits_sha256"] == teacher["logits_sha256"]
                     and r["candidate_logits_sha256"] == candidate["logits_sha256"],
                     "pair identity mismatch")
            _require(type(r["count"]) is int and r["count"] == 127
                     and all(type(r[k]) is int and 0 <= r[k] <= 127 for k in
                             ("teacher_hits", "candidate_hits", "top1_agreement"))
                     and all(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] >= 0
                             for k in ("kl_sum", "teacher_nll_sum", "candidate_nll_sum",
                                       "max_logit_delta")), "invalid observation")
            # A change in the hit count needs a disagreement. Two correct
            # predictions necessarily coincide, even with a large vocabulary.
            t, c, a = r["teacher_hits"], r["candidate_hits"], r["top1_agreement"]
            _require(t + c - r["count"] <= a <= r["count"] - abs(t-c),
                     "impossible top1 counts")
            records[arm] = r
        _require(len({(r["teacher_nll_sum"], r["teacher_hits"]) for r in records.values()}) == 1,
                 "inconsistent teacher")
        yield records


def _verify_aggregates(rows, pairs):
    _require(set(pairs) == set(PAIRS), "missing aggregate")
    for key, arm in PAIRS.items():
        records = [row[arm] for row in rows]
        n = len(records)*127
        def mean(field):
            return math.fsum(r[field] for r in records)/n
        teacher, candidate = mean("teacher_nll_sum"), mean("candidate_nll_sum")
        metrics = dict(documents=len(records), count=n, mean_kl=mean("kl_sum"),
                       teacher_mean_nll=teacher, candidate_mean_nll=candidate,
                       top1_agreement=mean("top1_agreement"), teacher_accuracy=mean("teacher_hits"),
                       candidate_accuracy=mean("candidate_hits"),
                       max_logit_delta=max(r["max_logit_delta"] for r in records),
                       **_ppl_metrics(teacher, candidate))
        _require(digest(pairs[key]) == digest(metrics), "recomputed aggregate mismatch")


def _counts(delta):
    return dict(better=int((delta < 0).sum()), worse=int((delta > 0).sum()),
                ties=int((delta == 0).sum()))


def _ppl_interval(point, draws):
    # Keep the independently reported log differences even if conversion of
    # one replicate is out of range. Never trim replicas to produce an interval.
    metrics = _ppl_metrics(0., float(point))
    with np.errstate(over="ignore", under="ignore"):
        ratios = np.exp(draws)
    reason = metrics["ppl_errors"].get("ppl_ratio")
    if not np.isfinite(ratios).all() or (ratios == 0).any() or reason:
        return dict(point=metrics["ppl_ratio"], lower=None, upper=None,
                    reason=reason or "bootstrap_out_of_range")
    # Interpolation can round an intermediate product to zero even when
    # both endpoints are positive representable subnormals.
    with np.errstate(under="ignore"):
        return _interval(metrics["ppl_ratio"], ratios)


def _summary(values, draws):
    mean = np.array([[math.fsum(col)/len(values) for col in arm.T]
                     for arm in values.transpose(1, 0, 2)])
    arms = {}
    for name, (kl, nll) in zip(ARMS, mean, strict=True):
        metrics = _ppl_metrics(0., float(nll/127))
        arms[name.upper()] = dict(kl=float(kl/127), nll=float(nll/127),
                                  ppl=metrics["candidate_ppl"],
                                  ppl_error=metrics["ppl_errors"].get("candidate_ppl"))
    contrasts = {}
    for label, j in (("E/D", 3), ("E/A0", 1)):
        delta = values[:, 2] - values[:, j]
        point = mean[2]-mean[j]
        differences = draws[:, 2]-draws[:, j]
        zero = int((draws[:, j, 0] == 0).sum())
        if mean[j, 0] == 0 or zero:
            ratio = dict(point=None if mean[j, 0] == 0 else float(mean[2, 0]/mean[j, 0]),
                         lower=None, upper=None, zero_replicates=zero,
                         reason="zero_point_denominator" if mean[j, 0] == 0
                         else "zero_bootstrap_denominator")
        else:
            ratio = _interval(mean[2, 0]/mean[j, 0], draws[:, 2, 0]/draws[:, j, 0])
        contrasts[label] = dict(
            kl_ratio=ratio, kl_difference=_interval(point[0]/127, differences[:, 0]/127),
            ppl_ratio=_ppl_interval(point[1]/127, differences[:, 1]/127),
            nll_difference=_interval(point[1]/127, differences[:, 1]/127),
            kl_counts=_counts(delta[:, 0]), ppl_counts=_counts(delta[:, 1]))
    return dict(documents=len(values), positions=len(values)*127, means=arms, contrasts=contrasts)


def _bootstrap(rows):
    rows = sorted(rows, key=lambda row: (row["e"]["domain"], row["e"]["doc_id"]))
    values = np.array([[(0., r["e"]["teacher_nll_sum"])] +
                       [(r[k]["kl_sum"], r[k]["candidate_nll_sum"]) for k in ARMS[1:]]
                       for r in rows], dtype=np.float64)
    rng = np.random.default_rng(SEED)
    total = np.zeros((REPS, len(ARMS), 2))
    domains = {}
    for domain, block in zip(sorted(w.DOMAINS), np.split(values, 4), strict=True):
        draws = np.empty_like(total)
        for i in range(0, REPS, 256):
            idx = rng.integers(64, size=(min(256, REPS-i), 64))
            draws[i:i+256] = block[idx].mean(axis=1)
        total += draws
        domains[domain] = _summary(block, draws)
    return dict(domains=domains, **_summary(values, total/4))


def _design(rows, trials):
    """Marginal scenarios at the v0 minimum, conditional on this one fit."""
    from .power import simulate
    sizes = {domain: 256 for domain in w.DOMAINS}
    scenarios = {}
    for arm in ("d", "a0"):
        pairs = {domain: {} for domain in sizes}
        for row in rows:
            e = row["e"]
            pairs[e["domain"]][e["doc_id"]] = (e["kl_sum"], row[arm]["kl_sum"])
        scenarios["E/"+arm.upper()] = simulate("kl", pairs, sizes, trials=trials,
                                              seed=SEED, bootstrap=REPS)
    return scenarios


def build(run, scores_sha256, *, power_trials=None):
    """Reconstruct development metrics from pinned scalar records, without logits."""
    root = Path(run)
    scores = _load(root/"scores.json", scores_sha256)
    rh = scores["runtime_sha256"]
    runtime = _load(root/"runtime.json", rh)
    reader = _reader(runtime, scores["study"])
    batch = runtime["batch"]
    rows = []
    for start, chunk in zip(range(0, 256, batch), scores["chunks"], strict=True):
        n = min(batch, 256-start)
        _require(chunk["folder"] == f"{start:04d}", "unexpected chunk order")
        folder = root/chunk["folder"]
        _require(not folder.is_symlink() and folder.resolve().parent == root.resolve(),
                 "unexpected chunk location")
        manifests = _manifests(folder, chunk, rh, reader, n)
        rows.extend(_observations(folder, chunk, manifests, start, n))
    for field in ("doc_id", "ids_sha256"):
        _require(len({row["e"][field] for row in rows}) == 256, "duplicate document or input")
    _verify_aggregates(rows, scores["pairs"])
    with np.errstate(over="raise", invalid="raise", divide="raise", under="raise"):
        result = _bootstrap(rows)
    if power_trials is not None:
        result["kl_design"] = _design(rows, power_trials)
    return dict(split="dev", confirmatory=False, budget_equality="not_assessed",
                identical_candidates=scores["study"]["identical_candidates"],
                bootstrap=dict(replicates=REPS, seed=SEED, unit="paired_document_within_domain",
                               percentiles=[2.5, 97.5], method="linear", numpy=np.__version__),
                provenance=dict(scores_sha256=scores_sha256, runtime_sha256=rh,
                                chunks_sha256=digest(scores["chunks"]), view_sha256=runtime["view_sha256"],
                                vocab_sha256=VOCAB, input_hashes=reader.hashes,
                                reporter_sha256=file_digest(Path(__file__))),
                limitations=["Development only. Intervals describe document resampling for fixed models.",
                             "Scalar records and logs checked. Raw logits, tokens and models not reopened.",
                             "No budget, byte parity, task or confirmation assessment.",
                             "A zero comparator KL leaves the ratio undefined. Any zero draw suppresses its CI."],
                **result)


def run(run, scores_sha256, out, *, power_trials=None):
    target = Path(out)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    return write_once(target, build(run, scores_sha256, power_trials=power_trials))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--scores-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--power-trials", type=int,
                        help="simulate marginal KL pass rates with 256 documents per domain")
    print(json.dumps({"report_sha256": run(**vars(parser.parse_args()))}))
