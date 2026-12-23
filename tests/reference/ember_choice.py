"""Score complete Ember choice tasks and separately reproduce the published prefixes."""
import argparse
import json
from collections import Counter
from pathlib import Path
import math
import time

from tokenizers import Tokenizer
from ember_eval import ROOT, SOURCE, torch, file_hash

MODEL = ROOT / "Ember-2B-LDLQ-rco.safetensors"
SHA = "27b4342707fbfbbfd7cec037ee4da0dff53c750fc454429df2400abe4c9842ce"
TASKS = ["winogrande", "piqa", "arc_challenge", "arc_easy", "hellaswag", "mmlu"]


def questions(bench, tok, name):
    """Reuse the upstream request builders, including their whitespace and BOS rules."""
    class Capture:
        def ids(self, text, bos=True):
            return bench.mac_lm.encode(tok, text, bos)

        def loglik(self, requests):
            self.requests = requests
            return [0.] * len(requests)

        def next_token(self, contexts, candidates):
            self.requests = [(ctx, candidates) for ctx in contexts]
            return [[0.] * 4] * len(contexts)

    sc = Capture()
    sc.tok = tok
    if name == "mmlu":
        bench.mmlu(sc, 100000)
        data = bench.read_jsonl("mmlu", "test.jsonl")
        seen = Counter()
        for row, req in zip(data, sc.requests, strict=True):
            subject = row["subject"]
            seen[subject] += 1
            yield [req], [1]*4, row["answer"], seen[subject] <= 10
    elif name == "winogrande":
        bench.winogrande(sc, None)
        for i, row in enumerate(bench.read_jsonl("winogrande", "winogrande_xl-validation.jsonl")):
            yield sc.requests[2*i:2*i+2], [1, 1], int(row["answer"])-1, i < 1000
    else:
        if name.startswith("arc"):
            items = bench.arc(None, "Easy" if name == "arc_easy" else "Challenge")
        else:
            items = getattr(bench, name)(None)
        bench.multiple_choice(sc, items, name)
        start = 0
        for i, (_, choices, gold) in enumerate(items):
            end = start + len(choices)
            yield sc.requests[start:end], list(map(len, choices)), gold, i < 1000
            start = end


def summarize(rows, name):
    count = hits = tokens = 0
    for requests, lengths, gold, _ in rows:
        scores = [s for _, _, values in requests for s in values]
        if len(scores) != len(lengths) or not all(map(math.isfinite, scores)):
            raise ValueError("Invalid prediction")
        if name in ("hellaswag", "arc_challenge"):
            scores = [s/max(1,n) for s,n in zip(scores, lengths)]
        pred = (int(scores[0] <= scores[1]) if name == "winogrande"
                else max(range(len(scores)), key=scores.__getitem__))
        hits += int(pred == gold)
        count += 1
        tokens += sum(len(c) + (0 if name == "mmlu" else len(d)) for c,d,_ in requests)
    return dict(n=count, correct=hits, accuracy=hits/count, tokens=tokens)


def shared_length(contexts):
    """Exact common token prefix, always leaving a position to score."""
    lo, hi = min(contexts), max(contexts)
    n = next((i for i,(a,b) in enumerate(zip(lo,hi)) if a != b), len(lo))
    return min(n, min(map(len, contexts))-1)


def score_subjects(sc, bench, requests, pending, path, backend):
    import decode
    from ember_generate import expand_cache
    data = bench.read_jsonl("mmlu", "test.jsonl")
    groups = {}
    for i in pending:
        groups.setdefault(data[i]["subject"], []).append(i)
    with path.open("a") as f:
        for subject, ids in groups.items():
            contexts = [requests[i][0] for i in ids]
            n = shared_length(contexts)
            prefix = decode.prefill(sc.model, contexts[0][:n])
            tails = [ctx[n:] for ctx in contexts]
            # Compare a complete prompt against its cached version before reuse.
            ref = sc.next_token([contexts[0]], requests[ids[0]][1])[0]
            batched = bench.Scorer(sc.model, sc.tok, sc.batch_tokens, min(sc.max_batch, 32))
            checked = False
            for batch in batched._batches(list(map(len, tails))):
                with decode.session(expand_cache(prefix, len(batch))):
                    values = batched.next_token([tails[i] for i in batch], requests[ids[0]][1])
                for i, vector in zip(batch, values, strict=True):
                    if i == 0:
                        error = max(abs(a-b) for a,b in zip(vector,ref))
                        if error > .01 or vector.index(max(vector)) != ref.index(max(ref)):
                            raise ValueError(f"{subject} prefix parity error {error}")
                        checked = True
                    requests[ids[i]][2] = vector
            if not checked:
                raise ValueError("Missing subject check")
            scores = [[i,requests[i][2]] for i in ids]
            f.write(json.dumps(dict(backend=backend, subject=subject, prefix=n, error=error,
                                    scores=scores),allow_nan=False)+"\n")
            f.flush()
            print(subject, len(ids), n, error, flush=True)
            del prefix


@torch.inference_mode()
def run_task(sc, bench, task, out, subset, backend):
    start = time.monotonic()
    path = out / (task + ".jsonl")
    rows = [([[c,d,None] for c,d in req], lens,gold,flag)
            for req,lens,gold,flag in questions(bench, sc.tok, task)]
    requests = [r for req,_,_,_ in rows for r in req]
    published = [row for row in rows if row[-1]]
    ref = json.loads((SOURCE / "runs/mac_eval/bench_s3_0002862.json").read_bytes())
    ref = next(x for x in ref["results"] if x["task"] == task)
    is_letter = task == "mmlu"
    def length(r):
        return len(r[0]) + (0 if is_letter else len(r[1]))
    if (len(published) != ref["n"] or
            sum(length(r) for row in published for r in row[0]) != ref["tokens"]):
        raise ValueError(f"{task} does not match upstream token counts")
    import hashlib
    digest = hashlib.sha256(json.dumps(rows, separators=(",",":")).encode()).hexdigest()
    header = dict(model=SHA, task=task, prompts=digest)
    if path.exists():
        with path.open() as f:
            if json.loads(next(f)) != header:
                raise ValueError("Stale predictions")
            for line in f:
                for i, vals in json.loads(line)["scores"]:
                    if not 0 <= i < len(requests) or len(vals) != (4 if is_letter else 1):
                        raise ValueError("Invalid request or score width")
                    if requests[i][2] is not None:
                        raise ValueError("Duplicate score")
                    requests[i][2] = vals
    else:
        path.write_text(json.dumps(header)+"\n")
    wanted = {id(r) for row in (published if subset else rows) for r in row[0]}
    idx = [i for i,r in enumerate(requests) if id(r) in wanted and r[2] is None]
    print(task, 'pending',len(idx),'requests',sum(length(requests[i]) for i in idx),'tokens',flush=True)
    total = 0
    if is_letter and not subset and idx:
        score_subjects(sc, bench, requests, idx, path, backend)
        idx = []
    with path.open("a") as f:
        for j, batch in enumerate(sc._batches([length(requests[i]) for i in idx])):
            ids = [idx[i] for i in batch]
            seqs, pos = [], []
            for i in ids:
                c,d,_ = requests[i]
                seqs.append(c if is_letter else c+d)
                pos.append([len(c)-1] if is_letter else list(range(len(c)-1,len(c)+len(d)-1)))
            lp = sc._run(seqs,pos)
            scores = []
            for i, v in zip(ids, lp, strict=True):
                d = requests[i][1]
                vals = v[0,d].tolist() if is_letter else [float(v[torch.arange(len(d)),d].sum())]
                requests[i][2] = vals
                scores.append([i,vals])
            del lp,v
            f.write(json.dumps(dict(backend=backend,scores=scores),allow_nan=False)+"\n")
            f.flush()
            total += sum(map(len,seqs))
            if j % 20 == 0:
                print(task,j,total, round(time.monotonic()-start,1),torch.cuda.max_memory_allocated(),flush=True)
    result = dict(**header, published=summarize(published,task))
    if not subset:
        result["full"] = summarize(rows,task)
    print(result,flush=True)
    (out / (task + (".prefix" if subset else ".full") + ".json")).write_text(json.dumps(result))


def main():
    from ember_packed import read_model
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--out", type=Path, default=ROOT/"choice01")
    parser.add_argument("--batch-tokens", type=int, default=4096)
    parser.add_argument("--prefix-only", action="store_true")
    parser.add_argument("--hip", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    if file_hash(MODEL) != SHA or file_hash(ROOT/"tokenizer.json") != "c3622d1829a9e355349d27915a274718b55a5f997e0bb6009c6a472b51ff2eff":
        raise ValueError("Model or tokenizer mismatch")
    model = read_model(MODEL).cuda()
    if args.hip:
        import ember_kda_hip
        ember_kda_hip.install()
    import bench
    bench.BENCH = str(ROOT/"benchdata")
    sc = bench.Scorer(model, Tokenizer.from_file(str(ROOT/"tokenizer.json")), args.batch_tokens, 128)
    for subset in ([True] if args.prefix_only else [True,False]):
        for task in args.tasks:
            run_task(sc,bench,task,args.out,subset,"hip" if args.hip else "reference")


if __name__ == "__main__":
    main()
