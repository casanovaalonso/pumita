"""Paired development accuracy, per-task changes, and exact McNemar tests."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np

from qwen_caldera_tasks import VOCAB, encode, load_items, record
from qwen_task_data import EXPANDED_SHA, MMLU_456_SHA, SMOKE_SHA


def paired(reference, candidate):
    """Match the question and label before counting wins or resampling."""
    def keys(rows):
        return [(r["task"], r["id"], r["answer"]) for r in rows]

    if not reference or keys(reference) != keys(candidate):
        raise ValueError("Mismatched or missing questions")
    result = {}
    for task in sorted({r["task"] for r in reference}):
        rows = [(a, b) for a, b in zip(reference, candidate) if a["task"] == task]
        changes = np.array([int(b["correct"]) - int(a["correct"]) for a, b in rows])
        wins, losses = int(sum(changes > 0)), int(sum(changes < 0))
        n = len(rows)
        k = wins + losses
        tail = sum(comb(k, j) for j in range(min(wins, losses) + 1))
        rng = np.random.default_rng(20261224)
        # A paired bootstrap of {-1,0,1} is a three-category multinomial.
        counts = rng.multinomial(n, [wins/n, losses/n, (n-k)/n], size=10000)
        ci = np.quantile(100 * (counts[:, 0] - counts[:, 1])/n, [.025, .975])
        result[task] = dict(count=n, reference_accuracy=sum(a["correct"] for a, b in rows)/n,
                            candidate_accuracy=sum(b["correct"] for a, b in rows)/n,
                            difference_pp=100*(wins-losses)/n, wins=wins, losses=losses,
                            changed_answers=sum(a["prediction"] != b["prediction"] for a, b in rows),
                            ci95_pp=ci.tolist(), mcnemar_exact_p=min(1., (2 * tail) / (1 << k)))
    return result


def read_run(folder, inputs, checkpoint=None):
    manifest = (folder/"run.json").read_bytes()
    info = json.loads(manifest)
    sha = sha256(manifest).hexdigest()
    scores = (folder/"scores.jsonl").read_bytes()
    items = load_items(inputs, 512)
    done = dict(count=len(items), run_sha256=sha, scores_sha256=sha256(scores).hexdigest())
    if (info["inputs_sha256"] != sha256(inputs).hexdigest() or info["count"] != len(items)
            or info["max_context"] != 512 or info["vocab"] != VOCAB or info["schema"] != 1
            or (not checkpoint and (folder/"complete.json").read_bytes() != encode(done))):
        raise ValueError("Incomplete or mismatched run")
    if checkpoint:
        items = items[:checkpoint]
        scores = b"".join(scores.splitlines(keepends=True)[:checkpoint])
    rows = []
    for line, item in zip(scores.splitlines(keepends=True), items, strict=True):
        expected = record(item, json.loads(line)["logprobs"], sha)
        if encode(expected) != line:
            raise ValueError("Corrupt score row")
        rows.append(expected)
    return info, rows


def compare(inputs, runs, checkpoint=None):
    raw = inputs.read_bytes()
    if sha256(raw).hexdigest() not in (SMOKE_SHA, EXPANDED_SHA, MMLU_456_SHA):
        raise ValueError("Unregistered development panel")
    names = ("stq", "h64", "mixed")
    if checkpoint and (checkpoint != 178 or sha256(b"".join(raw.splitlines(keepends=True)[:178])).hexdigest() != SMOKE_SHA):
        raise ValueError("Wrong checkpoint prefix")
    results = {name: read_run(runs/name, raw, checkpoint) for name in names}
    info = {name: results[name][0] for name in names}
    if (len({r["engine_sha256"] for r in info.values()}) != 1
            or len({r["model_sha256"] for r in info.values()}) != len(names)):
        raise ValueError("Require one common reader and three distinct models")
    speeds = {}
    for name in names:
        path = runs/name/f"generation-{checkpoint or info[name]['count']}.json"
        if path.exists():
            probe = json.loads(path.read_bytes())
            if probe["run_sha256"] != sha256((runs/name/"run.json").read_bytes()).hexdigest():
                raise ValueError("Wrong timing run")
            speeds[name] = probe["decode_tps"]
    return dict(scored=len(results["mixed"][1]), decode_tps=speeds, runs=info, comparisons={f"{ref}_to_{cand}": paired(results[ref][1], results[cand][1])
                for ref, cand in (("stq", "mixed"), ("h64", "mixed"), ("stq", "h64"))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--checkpoint", type=int, choices=[178])
    args = parser.parse_args()
    print(json.dumps(compare(args.inputs, args.runs, args.checkpoint), indent=2, allow_nan=False))
