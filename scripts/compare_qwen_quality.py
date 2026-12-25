"""CPU quality of full-vocabulary log-probability rows, with optional previous pack.

Centered logits equal centered log probabilities; absolute logits cannot be recovered
from this dump. Cosine is the mean of per-position centered-vector cosines.
"""

import argparse
import json
import math
from hashlib import file_digest, sha256
from pathlib import Path

import numpy as np


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def compare(reference, candidate, tokens, *, first=128, vocab=248320, block_rows=16):
    reference, candidate = Path(reference), Path(candidate)
    if (
        tokens.ndim != 2
        or not tokens.size
        or tokens.dtype.kind not in "iu"
        or tokens.min() < 0
        or tokens.max() >= vocab
        or block_rows < 1
        or not 0 <= first < tokens.shape[1] - 1
    ):
        raise ValueError("Invalid tokens or score geometry")
    count, width = tokens.shape
    per = width - 1 - first
    dtype = np.dtype([("pos", "<i8"), ("target", "<i4"), ("lp", "<f4", (vocab,))])
    n = count * per
    if any(p.stat().st_size != n * dtype.itemsize for p in (reference, candidate)):
        raise ValueError("Wrong binary score size")
    sums = np.zeros((count, 5), dtype=np.float64)
    with reference.open("rb") as a, candidate.open("rb") as b:
        for start in range(0, n, block_rows):
            size = min(block_rows, n - start)
            window, position = np.divmod(np.arange(start, start + size), per)
            position += first
            targets = tokens[window, position + 1]
            values = []
            for stream in (a, b):
                rows = np.fromfile(stream, dtype=dtype, count=size)
                if (
                    len(rows) != size
                    or not np.array_equal(rows["pos"], position)
                    or not np.array_equal(rows["target"], targets)
                ):
                    raise ValueError("Position or target mismatch")
                lp = rows["lp"].astype(np.float64)
                if not np.isfinite(lp).all() or lp.max() > 5e-5:
                    raise ValueError("Invalid log probabilities")
                log_z = np.log(np.exp(lp).sum(axis=1))
                if np.max(np.abs(log_z)) > 5e-5:
                    raise ValueError("Unnormalized log probabilities")
                values.append(lp - log_z[:, None])
            p, q = values
            kl = np.einsum("ij,ij->i", np.exp(p), p - q)
            if kl.min() < -1e-10:
                raise ValueError("Negative KL beyond tolerance")
            pc, qc = p - p.mean(axis=1, keepdims=True), q - q.mean(axis=1, keepdims=True)
            pn, qn = np.linalg.norm(pc, axis=1), np.linalg.norm(qc, axis=1)
            both_zero = (pn == 0) & (qn == 0)
            cosine = np.zeros(size, dtype=np.float64)
            np.divide(np.einsum("ij,ij->i", pc, qc), pn * qn, out=cosine, where=(pn * qn != 0))
            cosine[both_zero] = 1.0
            cosine = np.clip(cosine, -1, 1)
            idx = np.arange(size), targets
            np.add.at(
                sums, window, np.stack((-p[idx], -q[idx], kl, p.argmax(1) == q.argmax(1), cosine), axis=1)
            )
        if a.read(1) or b.read(1):
            raise ValueError("Trailing rows")
    keys = (
        "nll_reference",
        "nll_candidate",
        "kl_reference_to_candidate",
        "top1_agreement",
        "cosine_centered_logits",
    )
    summarize = lambda x: dict(zip(keys, map(float, x)))
    mean = sums.sum(axis=0) / n
    return dict(
        positions=n,
        first=first,
        vocab=vocab,
        window_size=width,
        tokens_sha256=sha256(tokens.astype("<i4").tobytes()).hexdigest(),
        ppl_reference=math.exp(mean[0]),
        ppl_candidate=math.exp(mean[1]),
        windows=[summarize(row / per) for row in sums],
        **summarize(mean),
    )


def validated_run(rows, receipt_path, corpus_hash, expected_model=None):
    receipt = json.loads(Path(receipt_path).read_bytes())
    if (
        receipt.get("passed") is not True
        or type(receipt.get("exit")) is not int
        or receipt["exit"] != 0
        or type(receipt.get("start")) is not int
        or receipt["start"] < 0
        or type(receipt.get("count")) is not int
        or receipt["count"] < 1
    ):
        raise ValueError("Unsuccessful receipt or invalid score range")
    if receipt.get("eval_sha256") != corpus_hash or receipt.get("rows_sha256") != digest(rows):
        raise ValueError("Receipt corpus or score digest mismatch")
    for key in ("engine_sha256", "model_sha256", "profile_sha256"):
        value = receipt.get(key)
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Invalid receipt identity: " + key)
    if not isinstance(receipt.get("sdk"), dict) or not receipt["sdk"]:
        raise ValueError("Missing SDK identity")
    if expected_model is not None and receipt["model_sha256"] != expected_model:
        raise ValueError("Unexpected model digest")
    return receipt


def measure(args):
    if args.window_size < 2 or args.vocab < 1 or not 0 <= args.first < args.window_size - 1:
        raise ValueError("Invalid dimensions")
    paths = [args.reference, args.candidate, args.run, args.corpus]
    if bool(args.previous) != bool(args.previous_run):
        raise ValueError("--previous and --previous-run are required together")
    if args.previous:
        paths += [args.previous, args.previous_run]
    before = {p: (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) for p in paths}
    ref_hash, corpus_hash = digest(args.reference), digest(args.corpus)
    if ref_hash != args.reference_sha256:
        raise ValueError("Unexpected teacher digest")
    receipt = validated_run(args.candidate, args.run, corpus_hash, args.model_sha256)
    raw = np.fromfile(args.corpus, dtype="<i4")
    if args.corpus.stat().st_size != raw.size * 4 or raw.size % args.window_size:
        raise ValueError("Invalid corpus size")
    all_tokens = raw.reshape(-1, args.window_size)
    start, count = receipt["start"], receipt["count"]
    if start + count > len(all_tokens):
        raise ValueError("Range outside corpus")
    tokens = all_tokens[start : start + count]
    options = dict(first=args.first, vocab=args.vocab, block_rows=args.block_rows)
    metrics = compare(args.reference, args.candidate, tokens, **options)
    report = dict(
        schema=1,
        teacher=ref_hash,
        reference_provenance="Supplied bytes; origin not independently certified",
        eval_sha256=corpus_hash,
        start=start,
        count=count,
        engine=receipt["engine_sha256"],
        model=receipt["model_sha256"],
        score=receipt["rows_sha256"],
        run=digest(args.run),
        receipt=receipt,
        metrics=metrics,
        cosine_definition="Mean per-position cosine of centered logits (= centered log probabilities); both zero: 1, exactly one zero: 0",
    )
    if args.baseline:
        baseline = json.loads(args.baseline.read_bytes())
        old = baseline["metrics"]
        if (
            baseline["teacher"] != ref_hash
            or baseline["engine"] != receipt["engine_sha256"]
            or any(
                old[k] != metrics[k] for k in ("positions", "first", "vocab", "window_size", "tokens_sha256")
            )
            or any(
                abs(a["nll_reference"] - b["nll_reference"]) > 1e-10
                for a, b in zip(old["windows"], metrics["windows"], strict=True)
            )
        ):
            raise ValueError("Historical teacher, engine or scoring range mismatch")
        historical_run = args.baseline.parent / "run.json"
        if historical_run.is_file():
            if digest(historical_run) != baseline["run"]:
                raise ValueError("Historical run receipt changed")
            historical_receipt = json.loads(historical_run.read_bytes())
            for key in ("start", "count", "engine_sha256", "profile_sha256", "sdk", "eval_sha256"):
                if historical_receipt[key] != receipt[key]:
                    raise ValueError("Historical/new protocol differs: " + key)
        elif "receipt" in baseline:
            for key in ("start", "count", "engine_sha256", "profile_sha256", "sdk", "eval_sha256"):
                if baseline["receipt"][key] != receipt[key]:
                    raise ValueError("Historical/new protocol differs: " + key)
        else:
            raise ValueError("Historical run.json is required to verify the protocol")
        report["historical"] = dict(
            path=str(args.baseline),
            sha256=digest(args.baseline),
            ppl_candidate=old["ppl_candidate"],
            kl_reference_to_candidate=old["kl_reference_to_candidate"],
        )
    if args.previous:
        previous = validated_run(args.previous, args.previous_run, corpus_hash)
        for key in ("start", "count", "engine_sha256", "profile_sha256", "sdk"):
            if previous[key] != receipt[key]:
                raise ValueError("Previous/new receipts disagree: " + key)
        old = compare(args.reference, args.previous, tokens, **options)
        report["previous"] = dict(metrics=old, receipt=previous, run=digest(args.previous_run))
        report["delta_new_minus_previous"] = {
            key: metrics[key] - old[key]
            for key in (
                "nll_candidate",
                "kl_reference_to_candidate",
                "top1_agreement",
                "cosine_centered_logits",
            )
        }
        report["ppl_new_over_previous"] = metrics["ppl_candidate"] / old["ppl_candidate"]
    if any(
        (p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino) != initial for p, initial in before.items()
    ):
        raise ValueError("Input changed during comparison")
    return report


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "run", "corpus", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--reference-sha256", required=True)
    p.add_argument("--model-sha256")
    for name in ("previous", "previous-run", "baseline"):
        p.add_argument("--" + name, type=Path)
    for name, default in (("first", 128), ("vocab", 248320), ("window-size", 256), ("block-rows", 16)):
        p.add_argument("--" + name, type=int, default=default)
    args = p.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    result = measure(args)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(text)
    return result


if __name__ == "__main__":
    main()
