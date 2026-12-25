"""Bounded FP64 reduction of paired Caldera score_top=0 log probability dumps."""
from hashlib import sha256
from pathlib import Path

import numpy as np


def normalized(rows, pos, targets):
    if not np.array_equal(rows["pos"], pos) or not np.array_equal(rows["target"], targets):
        raise ValueError("Position or target does not match the forced input")
    lp = rows["lp"].astype(np.float64)
    if not np.isfinite(lp).all() or lp.max() > 5e-5:
        raise ValueError("Invalid log probabilities")
    log_z = np.log(np.exp(lp).sum(axis=1))
    if np.max(np.abs(log_z)) > 5e-5:
        raise ValueError("Unnormalized log probabilities")
    # Correct FP32 rounding of the engine's log partition before KL.
    lp -= log_z[:, None]
    return lp


def compare(reference: Path, candidate: Path, tokens: np.ndarray, *, first=128, vocab=248320, block_rows=16):
    """Compare every vocabulary entry at each source position first..window_size-2."""
    if (tokens.ndim != 2 or not tokens.size or tokens.dtype.kind not in "iu" or block_rows < 1
            or not 0 <= first < tokens.shape[1]-1 or tokens.min() < 0 or tokens.max() >= vocab):
        raise ValueError("Invalid token stream or score range")
    count, width = tokens.shape
    per = width-1-first
    n = count*per
    dtype = np.dtype([("pos", "<i8"), ("target", "<i4"), ("lp", "<f4", (vocab,))])
    if any(path.stat().st_size != n*dtype.itemsize for path in (reference, candidate)):
        raise ValueError("Wrong binary score size")
    sums = np.zeros((count, 4), dtype=np.float64)
    with reference.open("rb") as a, candidate.open("rb") as b:
        for i in range(0, n, block_rows):
            length = min(block_rows, n-i)
            window, position = np.divmod(np.arange(i, i+length), per)
            position += first
            target = tokens[window, position+1]
            p, q = (normalized(np.fromfile(f, dtype=dtype, count=length), position, target) for f in (a, b))
            kl = np.einsum("ij,ij->i", np.exp(p), p-q)
            if np.min(kl) < -1e-10:
                raise ValueError("Negative KL beyond rounding tolerance")
            idx = np.arange(length), target
            np.add.at(sums, window, np.stack((-p[idx], -q[idx], kl, p.argmax(1) == q.argmax(1)), axis=1))
        if a.read(1) or b.read(1):
            raise ValueError("Unexpected trailing score rows")

    def summarize(values):
        return dict(nll_reference=values[0], nll_candidate=values[1],
                    kl_reference_to_candidate=values[2], top1_agreement=values[3])

    mean = sums.sum(axis=0)/n
    return dict(positions=n, first=first, vocab=vocab, window_size=width,
                tokens_sha256=sha256(tokens.astype("<i4").tobytes()).hexdigest(),
                ppl_reference=float(np.exp(mean[0])), ppl_candidate=float(np.exp(mean[1])),
                windows=[summarize(row/per) for row in sums], **summarize(mean))


def paired_intervals(h64_windows, stq_windows, *, seed=9070, draws=10000):
    """Paired window bootstrap of H64 minus STQ, using percentile intervals.

    Invalid inputs raise ValueError; a single window produces a degenerate
    interval and an explicit warning. Bootstrap indices are generated in
    batches, retaining only the three vectors required for quantiles.
    """
    if (type(seed) is not int or seed < 0 or type(draws) is not int
            or not 1 <= draws <= 1000000):
        raise ValueError("Invalid bootstrap seed or draws")
    try:
        if not h64_windows or len(h64_windows) != len(stq_windows):
            raise ValueError("Invalid paired windows")
        fields = ("nll_candidate", "kl_reference_to_candidate", "top1_agreement")
        diff = np.array([[a[f] - b[f] for f in fields]
                         for a, b in zip(h64_windows, stq_windows, strict=True)], dtype=np.float64)
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("Invalid paired window data") from exc
    if not np.isfinite(diff).all():
        raise ValueError("Invalid paired window data: non-finite difference")
    count = len(diff)
    rng = np.random.default_rng(seed)
    boot = np.empty((draws, 3), dtype=np.float64)
    batch = max(1, min(256, 1000000 // count))
    for start in range(0, draws, batch):
        end = min(start + batch, draws)
        indices = rng.integers(count, size=(end-start, count))
        # Keep the reduction order fixed as the batch size changes.
        for column in range(3):
            boot[start:end, column] = diff[:, column][indices].mean(axis=1)
    estimates = np.array([diff[:, column].mean() for column in range(3)])
    with np.errstate(over="ignore", invalid="ignore"):
        estimates[0] = np.exp(estimates[0])
        boot[:, 0] = np.exp(boot[:, 0])
    if not np.isfinite(estimates).all() or not np.isfinite(boot).all():
        raise ValueError("Invalid paired window data: non-finite interval")
    metrics = {}
    for column, field in enumerate(("ppl_h64_over_stq", *fields[1:])):
        lo, hi = np.quantile(boot[:, column], [.025, .975])
        metrics[field] = dict(estimate=float(estimates[column]), lo=float(lo), hi=float(hi))
    return dict(seed=seed, draws=draws, windows=count, confidence=0.95,
                method="paired window bootstrap, percentile", metrics=metrics,
                warning="One window: interval is degenerate and cannot measure between-window uncertainty" if count == 1 else None)


def digest(path):
    """Hash files incrementally; score dumps can be many GiB."""
    with Path(path).open("rb") as stream:
        from hashlib import file_digest
        return file_digest(stream, "sha256").hexdigest()


def compare_runs(reference, h64, stq, corpus, *, first=128, vocab=248320, window_size=256,
                 mixed=None, mixed_pack=None):
    """Validate candidate receipts and compare supplied reference bytes on CPU.

    A reference digest identifies supplied bytes, not their BF16 provenance.
    No model runtime, torch, or GPU library is imported by this entry point.
    """
    import json
    import re
    from serve_qwen_h64 import DIGESTS, MODEL, MODEL_SIZE, SDK_DLLS

    packs = {"h64": (DIGESTS[MODEL], MODEL_SIZE),
             # Published STQ identity: results/qwen4-caldera/panel-712.json.
             "stq": ("68764eee99973f03d2e5a1a52f89d29207b8abf6f7c2b84c7f9f8319d48b8703", 28514016766)}
    reference, corpus = Path(reference), Path(corpus)
    if (type(window_size) is not int or window_size < 2 or type(first) is not int
            or not 0 <= first < window_size-1 or type(vocab) is not int or vocab < 1):
        raise ValueError("Invalid score dimensions")
    if not corpus.stat().st_size or corpus.stat().st_size % (4*window_size):
        raise ValueError("Wrong int32 corpus size")
    corpus_hash = digest(corpus)
    records = {}
    folders = {"h64": Path(h64), "stq": Path(stq)}
    if (mixed is None) != (mixed_pack is None):
        raise ValueError("Supply both the mixed score folder and its pack")
    if mixed is not None:
        identity = digest(mixed_pack), Path(mixed_pack).stat().st_size
        if identity in packs.values():
            raise ValueError("Expected a distinct mixed model")
        folders["mixed"] = Path(mixed)
        packs["mixed"] = identity
    for model, folder in folders.items():
        receipt = json.loads((folder/"run.json").read_bytes())
        if receipt.get("passed") is not True or type(receipt.get("exit")) is not int or receipt["exit"] != 0:
            raise ValueError(f"Unsuccessful {model} receipt")
        if receipt.get("model") != model:
            raise ValueError(f"Wrong model in {model} receipt")
        if (receipt.get("model_sha256"), receipt.get("bytes")) != packs[model]:
            raise ValueError(f"Unknown {model} pack identity")
        for field in ("engine_sha256", "model_sha256", "profile_sha256", "eval_sha256", "rows_sha256"):
            if not isinstance(receipt.get(field), str) or not re.fullmatch("[0-9a-f]{64}", receipt[field]):
                raise ValueError(f"Invalid {field}")
        if receipt.get("sdk") != SDK_DLLS:
            raise ValueError("Unknown SDK identity")
        if receipt["profile_sha256"] not in (DIGESTS["control"], DIGESTS["frequency"]):
            raise ValueError("Unknown profile identity")
        if receipt["eval_sha256"] != corpus_hash:
            raise ValueError("Corpus digest mismatch")
        start, count = receipt.get("start"), receipt.get("count")
        if (type(start) is not int or type(count) is not int or start < 0 or count < 1
                or start+count > corpus.stat().st_size//(4*window_size)):
            raise ValueError("Invalid score range")
        expected = count*(window_size-1-first)*(12+4*vocab)
        rows = folder/"rows.bin"
        if rows.stat().st_size != expected or digest(rows) != receipt["rows_sha256"]:
            raise ValueError("Score size or digest mismatch")
        records[model] = (receipt, rows, digest(folder/"run.json"))
    a = records["h64"][0]
    for field in ("start", "count", "engine_sha256", "profile_sha256", "sdk", "eval_sha256"):
        if any(a[field] != rec[field] for rec, _, _ in records.values()):
            raise ValueError(f"Candidate receipts disagree on {field}")
    if reference.stat().st_size != records["h64"][1].stat().st_size:
        raise ValueError("Wrong reference score size")
    with corpus.open("rb") as stream:
        stream.seek(a["start"]*window_size*4)
        tokens = np.fromfile(stream, dtype="<i4", count=a["count"]*window_size).reshape(a["count"], window_size)
    result = dict(schema=1, teacher_rows=digest(reference),
                  reference_provenance="Not established; digest identifies supplied reference bytes only",
                  windows=list(range(a["start"], a["start"]+a["count"])), eval_sha256=corpus_hash)
    for model, (receipt, rows, receipt_hash) in records.items():
        result[model] = compare(reference, rows, tokens, first=first, vocab=vocab)
        result[model].update(score_hash=receipt["rows_sha256"], run_sha256=receipt_hash,
                             receipt={k: receipt[k] for k in ("model", "bytes", "model_sha256", "engine_sha256",
                                       "profile_sha256", "sdk", "start", "count", "passed", "exit", "eval_sha256")})
    result["paired_intervals"] = paired_intervals(result["h64"]["windows"], result["stq"]["windows"])
    if mixed is not None:
        result["mixed_vs"] = {}
        for control in ("h64", "stq"):
            stats = paired_intervals(result["mixed"]["windows"], result[control]["windows"])
            fields = stats["metrics"]
            fields["ppl_mixed_over_control"] = fields.pop("ppl_h64_over_stq")
            stats["difference"] = "mixed minus " + control
            result["mixed_vs"][control] = stats
    return result


def main(argv=None):
    import argparse
    import json
    parser = argparse.ArgumentParser(description="CPU comparison of BF16 reference rows against validated H64/STQ receipts")
    for option in ("reference", "h64", "stq", "corpus", "out"):
        parser.add_argument("--"+option, type=Path, required=True)
    parser.add_argument("--mixed", type=Path, help="Optional third Caldera scores directory")
    parser.add_argument("--mixed-pack", type=Path, help="Verify mixed identity against this model")
    parser.add_argument("--first", type=int, default=128)
    parser.add_argument("--vocab", type=int, default=248320)
    parser.add_argument("--window-size", type=int, default=256)
    args = parser.parse_args(argv)
    if args.out.exists():
        raise FileExistsError(args.out)
    result = compare_runs(args.reference, args.h64, args.stq, args.corpus,
                          first=args.first, vocab=args.vocab, window_size=args.window_size,
                          mixed=args.mixed, mixed_pack=args.mixed_pack)
    # Serialize before opening, and never overwrite a previous report.
    text = json.dumps(result, indent=2, allow_nan=False)+"\n"
    with args.out.open("x", encoding="utf-8") as stream:
        stream.write(text)
    return result


if __name__ == "__main__":
    main()
