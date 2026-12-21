"""MMLU zero-shot, following LookAtMyQuant eval_tasks.score_mmlu (2de6663)."""

import argparse
import hashlib
import json
import random
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
DATA = BUILD / "mmlu-all-test.parquet"
EXE = BUILD / "amd-fork/bin/qwen3_choices.exe"
MODES = {"BF16": 34, "LDLQ98k": -1, "Joint": -1}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(folder, n):
    sha = digest(DATA)
    if sha != "74a41822ce7d3def56e1682f958469c04642a5336a5ce912fa375fdb90fb25d7":
        raise ValueError("Different MMLU test split, verify sampling before using it")
    table = pq.read_table(DATA)
    indices = sorted(random.Random(0).sample(range(len(table)), n))
    rows = table.take(indices).to_pylist()
    tok = Tokenizer.from_file(str(BUILD / "Qwen3-8B/tokenizer.json"))

    def encode(s):
        return tok.encode(s, add_special_tokens=False).ids

    letters = [encode(" " + letter) for letter in "ABCD"]
    assert all(len(x) == 1 for x in letters)
    tokens = []
    for row in rows:
        assert len(row["choices"]) == 4 and 0 <= row["answer"] < 4
        subject = row["subject"].replace("_", " ")
        lines = [
            f"The following are multiple choice questions (with answers) about {subject}.",
            "",
            row["question"],
        ]
        lines.extend(f"{letter}. {text}" for letter, text in zip("ABCD", row["choices"]))
        tokens.append(encode("\n".join([*lines, "Answer:"])))
    lengths = list(map(len, tokens))
    path = folder / "inputs.txt"
    with path.open("w", encoding="ascii", newline="\n") as f:
        print(n, max(lengths), *(x[0] for x in letters), file=f)
        for i, ids in zip(indices, tokens):
            print(i, len(ids), *ids, file=f)
    print(n, "questions,", sum(lengths), "tokens, longest", max(lengths), flush=True)
    return dict(
        dataset="cais/mmlu/all/test",
        dataset_sha256=sha,
        inputs_sha256=digest(path),
        seed=0,
        rows=indices,
        subjects=[r["subject"] for r in rows],
        gold=[r["answer"] for r in rows],
        letter_ids=[x[0] for x in letters],
        prompt_tokens=sum(lengths),
    )


def run(folder, mode, report):
    model = BUILD / f"Qwen3-8B-{mode}.gguf"
    output = folder / f"{mode}.txt"
    start = time.monotonic()
    with (folder / f"{mode}.log").open("wb") as log:
        subprocess.run(
            [EXE, model, str(MODES.get(mode, -1)), folder / "inputs.txt", output],
            check=True,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    seconds = time.monotonic() - start
    data = np.loadtxt(output, ndmin=2)
    assert data.shape == (len(report["rows"]), 5) and np.isfinite(data).all()
    np.testing.assert_array_equal(data[:, 0], report["rows"])
    pred = np.argmax(data[:, 1:], axis=1)
    correct = pred == report["gold"]
    print(mode, int(correct.sum()), "correct,", round(seconds, 1), "s", flush=True)
    return dict(
        correct=int(correct.sum()),
        acc=float(correct.mean()),
        pred=pred.tolist(),
        seconds=round(seconds, 2),
        gpu_layers=MODES.get(mode, -1),
        gguf_sha256=digest(model),
    )


def compare(results, gold, a, b):
    before = np.array(results[a]["pred"])
    after = np.array(results[b]["pred"])
    return dict(
        changed=int((before != after).sum()),
        lost=int(((before == gold) & (after != gold)).sum()),
        gained=int(((before != gold) & (after == gold)).sum()),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument(
        "--candidate", help="Score an additional local Qwen3-8B GGUF against frozen results"
    )
    args = parser.parse_args()
    if args.candidate:
        mode = args.candidate
        if not re.fullmatch(r"[A-Za-z0-9_-]+", mode) or mode in MODES:
            parser.error("Choose a new model suffix")
        base = ROOT / f"results/trellis-amd/qwen3-mmlu-{args.limit}.json"
        original = json.loads(base.read_text())
        folder = BUILD / f"qwen3-mmlu-{args.limit}-{mode}"
        folder.mkdir(exist_ok=True)
        report = prepare(folder, args.limit)
        if any(original[k] != v for k, v in report.items()):
            raise ValueError("Different MMLU prompts or split")
        results = report["models"] = original["models"]
        results[mode] = run(folder, mode, report)
        report["pairs"] = {
            a + "->" + mode: compare(results, report["gold"], a, mode) for a in MODES
        }
        report["baseline_sha256"] = digest(base)
        print(report["pairs"])
        base.with_name(f"{base.stem}-{mode}.json").write_text(json.dumps(report, indent=2) + "\n")
        raise SystemExit(0)
    folder = BUILD / f"qwen3-mmlu-{args.limit}"
    folder.mkdir(exist_ok=True)
    report = prepare(folder, args.limit)
    results = report["models"] = {}
    for mode in MODES:
        results[mode] = run(folder, mode, report)
        (folder / "partial.json").write_text(json.dumps(report, indent=2))
    report["pairs"] = {
        a + "->" + b: compare(results, report["gold"], a, b)
        for a, b in [("BF16", "LDLQ98k"), ("BF16", "Joint"), ("LDLQ98k", "Joint")]
    }
    print(report["pairs"])
    (ROOT / f"results/trellis-amd/qwen3-mmlu-{args.limit}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
