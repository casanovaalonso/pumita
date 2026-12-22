"""Evaluate a full GGUF pair with bounded temporary logit storage."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

import numpy as np

from evaluation.score import DocumentScores


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_capture(path, ids, expected_vocab=None):
    with path.open("rb") as f:
        header = f.read(16)
        if len(header) != 16:
            raise ValueError("Incomplete header")
        vocab, window, start, rows = struct.unpack("<4I", header)
        if (window, start, rows) != (256, 128, 127) or vocab < 2:
            raise ValueError("Unexpected output mask")
        if expected_vocab is not None and vocab != expected_vocab:
            raise ValueError("Unexpected vocabulary size")
        tokens = np.fromfile(f, dtype="<i4", count=window)
        if not np.array_equal(tokens, ids):
            raise ValueError("Tokenizer mismatch")
        if path.stat().st_size != 16 + 4*(window + vocab*rows):
            raise ValueError("Unexpected capture size")
        return np.fromfile(f, dtype="<f4").reshape(rows, vocab)


def score_pair(scores, reference, candidate, record, hashes, expected_vocab=None):
    ids = np.asarray(record["tokens"], dtype="<i4")
    mask = np.zeros(256, dtype=bool)
    mask[128:255] = True
    logits = [read_capture(path, ids, expected_vocab) for path in (reference, candidate)]
    meta = [dict(doc_id=record["id"], vocab_size=values.shape[1], rows=list(range(128, 255)),
                 model_sha256=hashes[key], vocab_sha256=hashes["vocab"],
                 ids_sha256=hashlib.sha256(ids).hexdigest(),
                 logits_sha256=hashlib.sha256(values).hexdigest())
            for key, values in zip(("teacher", "candidate"), logits)]
    return dict(domain=record["domain"], **scores.add(record["id"], *logits, ids, mask, *meta))


def evaluate(args):
    raw = json.loads(args.manifest.read_bytes())
    records = raw["records"][args.start:args.start + args.count]
    if len(records) != args.count or len(set(r["id"] for r in records)) != args.count:
        raise ValueError("Missing or repeated documents")
    if min(args.chunk, args.count) <= 0 or args.start < 0:
        raise ValueError("Invalid document range")
    audit = json.loads(args.audit.read_bytes())
    models = ["teacher", "candidate"]
    if args.control:
        models.insert(1, "control")
    for key in models:
        model = getattr(args, key)
        if audit[key + "_bytes"] != model.stat().st_size or audit[key + "_mtime"] != model.stat().st_mtime_ns:
            raise ValueError("Model changed after audit")
    args.out.mkdir()
    scores = {key: DocumentScores() for key in models[1:]}
    text_digest = hashlib.sha256()
    hashes = audit["sha256"]
    settings = [str(x) for x in (args.layers, args.ubatch, args.cpu_moe)]
    for base in range(0, args.count, args.chunk):
        group = records[base:base + args.chunk]
        need = (len(group) + 2)*(1040 + audit["vocab_size"]*127*4)
        if shutil.disk_usage(args.out).free < need + (1 << 30):
            raise OSError("Insufficient space for temporary logits")
        with tempfile.TemporaryDirectory(dir=args.out) as folder:
            docs, ref, cand = [Path(folder) / name for name in ("docs", "ref", "cand")]
            for directory in (docs, ref, cand):
                directory.mkdir()
            for i, record in enumerate(group):
                path = args.docs / f"{args.start + base + i:04}.txt"
                raw_text = path.read_bytes()
                if hashlib.sha256(raw_text).hexdigest() != record["sha256"]:
                    raise ValueError("Source document changed")
                text_digest.update(raw_text + b"\n")
                (docs / path.name).write_bytes(raw_text)
            with (args.out / f"{base:04}.log").open("xb") as log:
                for key in models:
                    folder, pending = (ref, "0") if key == "teacher" else (cand, "1")
                    print(time.strftime("%H:%M:%S"), key, base, len(group), flush=True)
                    cmd = [args.exe, getattr(args, key), docs, folder, *settings, pending, str(args.cache)]
                    with subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT) as proc:
                        try:
                            if key != "teacher":
                                for i, record in enumerate(group):
                                    name = f"{i:06}.bin"
                                    while not (cand / name).exists():
                                        if proc.poll() is not None and not (cand / name).exists():
                                            raise RuntimeError(f"Missing logits in {name}")
                                        time.sleep(0.2)
                                    score = score_pair(scores[key], ref / name, cand / name, record,
                                                       dict(hashes, candidate=hashes[key]), audit["vocab_size"])
                                    file = "scores.jsonl" if key == "candidate" else "control.jsonl"
                                    with (args.out / file).open("a") as out:
                                        print(json.dumps(score, allow_nan=False), file=out)
                                    if key == "candidate":
                                        (ref / name).unlink()
                                    (cand / name).unlink()
                                    print(time.strftime("%H:%M:%S"), key, scores[key].metrics(), flush=True)
                            if proc.wait():
                                raise subprocess.CalledProcessError(proc.returncode, cmd)
                        finally:
                            if proc.poll() is None:
                                proc.kill()
            if any(ref.iterdir()) or any(cand.iterdir()):
                raise ValueError("Unexpected extra capture")
    for key in models:
        if digest(getattr(args, key)) != hashes[key]:
            raise ValueError("Model hash mismatch after scoring")
    for name, sha in audit.get("other_shards", {}).items():
        if Path(name).name != name or digest(args.teacher.parent / name) != sha:
            raise ValueError("Teacher shard mismatch after scoring")
    report = dict(metrics=scores["candidate"].metrics(), sha256=hashes, executable_sha256=digest(args.exe),
                  documents_sha256=text_digest.hexdigest(), manifest_sha256=digest(args.manifest),
                  audit_sha256=digest(args.audit), start=args.start, count=args.count,
                  layers=args.layers, ubatch=args.ubatch, cache_mib=args.cache, cpu_moe=args.cpu_moe,
                  scores_sha256=digest(args.out / "scores.jsonl"), rows=[128, 254])
    if args.control:
        report.update(control=scores["control"].metrics(), control_sha256=digest(args.out / "control.jsonl"))
    if "other_shards" in audit:
        report["other_shards"] = audit["other_shards"]
    with (args.out / "summary.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("exe", "teacher", "candidate", "docs", "manifest", "audit", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--control", type=Path, help="Second student scored on the same teacher logits")
    for key, default in dict(start=0, count=32, chunk=32, layers=99, ubatch=128,
                             cpu_moe=1, cache=2048).items():
        parser.add_argument("--" + key, type=int, default=default)
    evaluate(parser.parse_args())
