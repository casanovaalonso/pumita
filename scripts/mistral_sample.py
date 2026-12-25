"""Check four fixed H64 experts against the original MXFP4 on separate text rows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from pumita.adapters.mistral5_nano import Mistral5NanoAdapter
from pumita.calibration import calibrate
from pumita.core import ExpertSpec
from pumita.quantizers import HipQuantizer, decode_matrix

SAMPLE = [(0, 0), (10, 170), (20, 340), (27, 459)]


def output(x, matrices):
    up, down = matrices
    h = np.maximum(16 * np.tanh((x @ up.T) / 16), 0)
    return (h * h) @ down.T


def compare(reference, candidate):
    a = reference.astype(np.float64).ravel()
    b = candidate.astype(np.float64).ravel()
    if not np.isfinite(b).all() or not (np.linalg.norm(a) > 0 and np.linalg.norm(b) > 0):
        raise ValueError("Invalid expert output")
    return dict(
        relative_l2=float(np.linalg.norm(a - b) / np.linalg.norm(a)),
        cosine=float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))),
    )


def main(source, run, encoders, table, out):
    complete = json.loads((run / "complete.json").read_bytes())
    fit = Mistral5NanoAdapter(source, run / "fit")
    dev = Mistral5NanoAdapter(source, run / "dev")
    if complete["source"] != fit.source_identity or fit.source_identity != dev.source_identity:
        raise ValueError("Wrong model for the teacher captures")
    teachers = [
        json.loads((run / split / "layer-00.json").read_bytes())["teacher"] for split in ("fit", "dev")
    ]
    if teachers[0]["corpus_sha256"] == teachers[1]["corpus_sha256"] or any(
        t["revision"] != complete["revision"] for t in teachers
    ):
        raise ValueError("Expected distinct corpora and the same teacher")
    out.mkdir(parents=True, exist_ok=False)
    stats = calibrate(fit, out / "stats.json")
    dev_id = dev.identity
    counts = np.asarray(stats.counts)
    report = dict(
        fit=stats.identity,
        dev=dev_id,
        covered=int(np.count_nonzero(counts)),
        total=counts.size,
        min=int(counts.min()),
        median=float(np.median(counts)),
        max=int(counts.max()),
        routes=int(counts.sum()),
        teachers=teachers,
        samples=[],
    )
    print("Validated calibration", report["covered"], "/", counts.size, flush=True)
    with HipQuantizer(encoders, table) as enc:
        report["table"] = enc.table_sha256
        report["encoder"] = hashlib.sha256((encoders / "trellis_tiled.dll").read_bytes()).hexdigest()
        for ordinal, expert in SAMPLE:
            key = ExpertSpec(ordinal, expert)
            train = fit.activations(key)
            test = dev.activations(key)
            item = dict(
                ordinal=ordinal,
                physical=fit.physical_layer_ids[ordinal],
                expert=expert,
                fit=len(train),
                dev=len(test),
            )
            report["samples"].append(item)
            if not len(train) or not len(test):
                item["status"] = "missing activation rows"
                print(json.dumps(item), flush=True)
                continue
            pair = fit.weights(key)
            expected = output(test, pair)
            for name, rows in [("uncalibrated", train[:0]), ("calibrated", train)]:
                matrices = []
                digests = {}
                for role, w, g in zip(fit.spec.roles, pair, fit.moments(rows, pair), strict=True):
                    raw = enc.encode(w, g, len(rows), "h64")
                    if len(raw) != 884736 or raw != enc.encode(w, g, len(rows), "h64"):
                        raise ValueError("Unexpected H64 size or repeat mismatch")
                    digests[role] = hashlib.sha256(raw).hexdigest()
                    matrices.append(decode_matrix(raw, *w.shape, "h64", table))
                item[name] = dict(**compare(expected, output(test, matrices)), sha256=digests)
            print(json.dumps(item), flush=True)
    if fit.identity != stats.identity or dev.identity != dev_id:
        raise ValueError("Data changed during the sample")
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "run", "encoders", "table", "out"):
        parser.add_argument(key, type=Path)
    main(**vars(parser.parse_args()))
