"""Zero-shot ARC-Challenge. From repo root, use --prepare-only to validate without inference.

Task definition: EleutherAI/lm-evaluation-harness lm_eval/tasks/arc/arc_challenge.yaml
(inherits arc_easy.yaml), lm_eval/api/task.py multiple_choice process_results.
Data: https://huggingface.co/datasets/allenai/ai2_arc/resolve/main/ARC-Challenge/test-00000-of-00001.parquet
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess

DATA_SHA = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
MODELS = {
    "q4km": Path.home() / ".lmstudio/models/lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf",
    "trellis2": Path("build/Qwen4-35B-A3B-Q4KM-Trellis2.gguf"),
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(row):
    labels = row["choices"]["label"]
    choices = row["choices"]["text"]
    if not (3 <= len(choices) <= 5 and len(set(labels)) == len(labels) == len(choices) and all(choices)):
        raise ValueError("invalid choices")
    return dict(id=row["id"], prompt=f"Question: {row['question']}\nAnswer:",
                choices=choices, gold=labels.index(row["answerKey"]))


def write_input(path, docs):
    with path.open("xb") as f:
        def count(n):
            f.write(struct.pack("<I", n))

        def string(s):
            data = s.encode("utf-8")
            count(len(data))
            f.write(data)

        count(len(docs))
        for doc in docs:
            string(doc["prompt"])
            count(len(doc["choices"]))
            for choice in doc["choices"]:
                string(" " + choice)


def predictions(doc, ll):
    choices = doc["choices"]
    if len(ll) != len(choices) or not all(math.isfinite(x) and x <= 0 for x in ll):
        raise ValueError("invalid likelihoods")
    indices = range(len(ll))
    # Python len counts Unicode characters of the original choice, excluding the delimiter.
    return dict(acc=max(indices, key=ll.__getitem__),
                acc_norm=max(indices, key=lambda i: ll[i] / len(choices[i])))


def read_scores(path, docs):
    tokens = hashlib.sha256()
    rows = []
    with path.open(encoding="ascii") as f:
        for i, doc in enumerate(docs):
            ll = []
            for j in range(len(doc["choices"])):
                fields = f.readline().split()
                if len(fields) < 4 or fields[:2] != [str(i), str(j)]:
                    raise ValueError(f"missing or out-of-order score at {i}/{j}")
                tokens.update((" ".join(fields[3:]) + "\n").encode())
                ll.append(float(fields[2]))
            rows.append(dict(ll=ll, **predictions(doc, ll)))
        if f.read():
            raise ValueError("trailing scores")
    return tokens.hexdigest(), rows


def metrics(rows, key):
    a, b = MODELS
    correct = {m: [r[m][key] == r["gold"] for r in rows] for m in MODELS}
    rates = {m: sum(vals) / len(rows) for m, vals in correct.items()}
    return dict(**rates, delta=rates[b] - rates[a],
                q4km_only=sum(x and not y for x, y in zip(correct[a], correct[b])),
                trellis2_only=sum(y and not x for x, y in zip(correct[a], correct[b])),
                agreement=sum(r[a][key] == r[b][key] for r in rows) / len(rows))


def verify_prefix(docs, shared, direct):
    if shared[0] != direct[0]:
        raise ValueError("prefix check token mismatch")
    worst = 0.0
    for doc, a, b in zip(docs, shared[1], direct[1], strict=True):
        for normalized in (False, True):
            def rank(row):
                return sorted(range(len(doc["choices"])), key=lambda i:
                              row["ll"][i] / (len(doc["choices"][i]) if normalized else 1))
            if rank(a) != rank(b):
                raise ValueError(f"prefix rank mismatch for {doc['id']}")
        worst = max(worst, *(abs(x-y) for x, y in zip(a["ll"], b["ll"], strict=True)))
    if worst > 0.1:
        raise ValueError(f"prefix score difference {worst} exceeds 0.1 nat")
    return worst


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--data", type=Path, default=Path("build/arc/test.parquet"))
    parser.add_argument("--exe", type=Path, default=Path("build/arc/moe_arc.exe"))
    parser.add_argument("--layers", type=int, default=0)
    parser.add_argument("--q4km", type=Path, default=MODELS["q4km"])
    parser.add_argument("--trellis2", type=Path, default=MODELS["trellis2"])
    parser.add_argument("--verify-prefix", action="store_true")
    parser.add_argument("--direct", dest="mode", action="store_const", const="direct",
                        default="direct", help="decode every choice independently (default)")
    parser.add_argument("--limit", type=int, default=1172)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 1172 or not 0 <= args.layers <= 999:
        parser.error("invalid limit or GPU layer count")
    return args


def main():
    args = parse_args()
    if digest(args.data) != DATA_SHA:
        raise ValueError("unexpected ARC-Challenge parquet SHA256")
    import pyarrow.parquet as pq
    docs = [prepare(r) for r in pq.read_table(args.data).to_pylist()]
    if len(docs) != 1172 or len({d["id"] for d in docs}) != len(docs):
        raise ValueError("incomplete test split")
    docs = docs[:args.limit]
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    inputs = out / "input.bin"
    write_input(inputs, docs)
    summary = dict(task="arc_challenge", split="test", shots=0, count=len(docs),
                   full=len(docs) == 1172, data_sha256=DATA_SHA, inputs_sha256=digest(inputs))
    print(json.dumps(summary), flush=True)
    if args.prepare_only:
        return
    env = dict(os.environ, GGML_VK_DISABLE_COOPMAT_MAINTENANCE1="1")
    if args.layers == 0:
        env["GGML_DISABLE_VULKAN"] = "1"
    mode = args.mode
    summary.update(layers=args.layers, exe_sha256=digest(args.exe), models={}, mode=mode,
                   GGML_VK_DISABLE_COOPMAT_MAINTENANCE1="1")
    checks = docs[:3]
    if args.verify_prefix:
        write_input(out / "check.bin", checks)

    def run(model, batch, source, tag, method):
        scores = out / (tag + ".txt")
        with (out / (tag + ".log")).open("xb") as log:
            subprocess.run([args.exe, model, source, scores, str(args.layers), method], check=True,
                           stdout=log, stderr=subprocess.STDOUT, env=env)
        return read_scores(scores, batch)

    for name, model in (("q4km", args.q4km), ("trellis2", args.trellis2)):
        summary["models"][name] = dict(path=str(model.resolve()), sha256=digest(model))
        if args.verify_prefix:
            trials = [run(model, checks, out / "check.bin", name + "-" + m, m)
                      for m in ("shared", "direct")]
            difference = verify_prefix(checks, *trials)
            summary["models"][name]["prefix_max_abs_nats"] = difference
            print(name, "prefix maximum absolute difference in nats", difference, flush=True)
        fingerprint, results = run(model, docs, inputs, name, mode)
        if summary.setdefault("tokens_sha256", fingerprint) != fingerprint:
            raise ValueError("models tokenized the test differently")
        for doc, result in zip(docs, results, strict=True):
            doc[name] = result
    with (out / "scores.jsonl").open("x", encoding="utf-8") as f:
        for doc in docs:
            print(json.dumps(doc), file=f)
    for key in ("acc", "acc_norm"):
        summary[key] = metrics(docs, key)
    report = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
