"""Audit saved RCO predictions against Ember's original benchmark functions."""
from collections import Counter
import json
from pathlib import Path
import sys

from ember_eval import ROOT, SOURCE, REV, WEIGHTS, checkpoint, file_hash
from ember_choice import MODEL, SHA, TASKS
from ember_generate import grade_math
from tokenizers import Tokenizer


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(x) for x in path.read_bytes().splitlines()]


def score_choice(bench, tok, name):
    """Feed stored likelihoods back into the original scorers without inference."""
    folder = ROOT / "choice01"
    path = folder / (name + ".jsonl")
    header, *batches = lines(path)
    if header["model"] != SHA or header["task"] != name:
        raise ValueError(f"{name} has the wrong model or task")
    table = {}
    for batch in batches:
        for i, vector in batch["scores"]:
            if i in table or len(vector) != (4 if name == "mmlu" else 1):
                raise ValueError(f"Bad {name} score")
            table[i] = vector
    if sorted(table) != list(range(len(table))):
        raise ValueError(f"Incomplete {name}")
    ref = read(SOURCE / "runs/mac_eval/bench_s3_0002862.json")
    official = next(r for r in ref["results"] if r["task"] == name)
    metric = "acc_norm" if name in ("hellaswag", "arc_challenge") else "acc"
    record = read(folder / (name + ".full.json"))

    class Replay:
        def ids(self, text, bos=True):
            return bench.mac_lm.encode(tok, text, bos)

        def loglik(self, requests):
            self.coverage = len(requests)
            return [table[i][0] for i in range(len(requests))]

        def next_token(self, contexts, candidates):
            rows = bench.read_jsonl("mmlu", "test.jsonl")
            counts, positions = Counter(), []
            for i, item in enumerate(rows):
                subject = item["subject"]
                counts[subject] += 1
                if len(contexts) == len(rows) or counts[subject] <= 10:
                    positions.append(i)
            if len(positions) != len(contexts):
                raise ValueError("MMLU coverage")
            self.coverage = len(positions)
            return [table[i] for i in positions]

    sc = Replay()
    sc.tok = tok
    for mode, limit in [("published", 1000), ("full", None)]:
        if name == "mmlu":
            result = bench.mmlu(sc, 10 if limit else 100000)
        elif name == "winogrande":
            result = bench.winogrande(sc, limit)
        else:
            if name.startswith("arc"):
                items = bench.arc(limit, "Easy" if name == "arc_easy" else "Challenge")
            else:
                items = getattr(bench, name)(limit)
            result = bench.multiple_choice(sc, items, name)
        saved = record[mode]
        if (result["n"] != saved["n"] or result[metric] != saved["accuracy"]
                or saved["correct"] != round(saved["n"] * result[metric])):
            raise ValueError(f"Failed replay {name} {mode}")
    if sc.coverage != len(table) or record["published"]["tokens"] != official["tokens"]:
        raise ValueError(f"Bad coverage {name}")
    record.update(fp32_published=official[metric], metric=metric, scores_sha256=file_hash(path))
    if name == "mmlu":
        record["cache_checks"] = {b["subject"]: b["error"] for b in batches if "subject" in b}
    return record


def score_math():
    data = lines(ROOT / "benchdata/gsm8k/test.jsonl")
    def checked(task, expected):
        path = ROOT / "generated" / (task + ".jsonl")
        rows = sorted(lines(path), key=lambda x:x["i"])
        if [x["i"] for x in rows] != list(expected) or len({x["run"] for x in rows}) != 1:
            raise ValueError("Wrong set of GSM8K items")
        for row in rows:
            if row["model"] != SHA or row["task"] != task:
                raise ValueError("Wrong GSM8K trial")
            scores = grade_math(data[row["i"]], row["output"])
            if any(row[k] != v for k,v in scores.items()):
                raise ValueError("GSM8K score mismatch")
        return rows
    main = checked("gsm8k",range(5,1319))
    swapped = checked("gsm8k_swap",range(5))

    def totals(rows):
        return dict(n=len(rows), correct=sum(x["flexible"] for x in rows),
                    strict_correct=sum(x["strict"] for x in rows))
    return dict(published=totals(main[:100]), fixed_shots=totals(main), swapped_shots=totals(swapped),
                full=totals(main+swapped), metric="flexible", fp32_published=.15,
                predictions_sha256=[file_hash(ROOT / f"generated/{task}.jsonl")
                                    for task in ("gsm8k","gsm8k_swap")])


def code(task, n, original):
    report = read(ROOT / f"generated/{task}.grades.json")
    grades = report.pop("grades")
    if (len(grades) != n or report["n"] != n or report["model"] != SHA
            or report["predictions_sha256"] != file_hash(ROOT / f"generated/{task}.jsonl")
            or list(grades.values()).count("pass") != report["passed"]):
        raise ValueError(f"{task} grade mismatch")
    report.update(fp32_published=original/n, counts=Counter(grades.values()))
    return report


def main(output):
    if file_hash(MODEL) != SHA:
        raise ValueError("Wrong model")
    checkpoint()
    import bench
    bench.BENCH = str(ROOT/"benchdata")
    manifest = read(ROOT/"benchdata/manifest.json")
    for name, info in manifest.items():
        if file_hash(ROOT/"benchdata"/(name+".jsonl")) != info["jsonl"]:
            raise ValueError(name)
    tok = Tokenizer.from_file(str(ROOT/"tokenizer.json"))
    report = dict(model=SHA, source=REV, weights=WEIGHTS, data=manifest,
                  humaneval=code("humaneval",164,47), mbpp=code("mbpp",500,172),
                  gsm8k=score_math())
    for name in TASKS:
        report[name] = score_choice(bench,tok,name)
        print(name, report[name]["full"])
    with output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
