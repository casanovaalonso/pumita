"""Greedy Ember RCO predictions following upstream mac_eval (Apache-2.0).

Use the pinned gen_eval and mbpp_eval templates, token boundaries, caches,
stops and scoring conventions. No model-generated program is executed here.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter

ROOT = Path("build/ember-2b")
RCO = "27b4342707fbfbbfd7cec037ee4da0dff53c750fc454429df2400abe4c9842ce"
TOK = "c3622d1829a9e355349d27915a274718b55a5f997e0bb6009c6a472b51ff2eff"
LIMITS = {"humaneval": 384, "mbpp": 512, "gsm8k": 320, "gsm8k_swap": 320}
MATH_STOPS = ("\n\n", "Question:")


def trim(text, stops):
    return text[:min((text.index(s) for s in stops if s in text), default=len(text))]


def grade_math(item, text):
    def number(s):
        try:
            return float(s.replace(",", "").replace("$", "").strip().rstrip("."))
        except ValueError:
            return None

    text = trim(text, MATH_STOPS)
    gold = number(item["answer"].split("####")[-1])
    if gold is None:
        raise ValueError("Invalid GSM8K answer")
    match = re.search(r"####\s*(-?[\d\.,\$]+)", text)
    nums = re.findall(r"-?\d[\d,]*\.?\d*", text)
    return dict(gold=gold, output=text, strict=bool(match) and number(match.group(1)) == gold,
                flexible=bool(nums) and number(nums[-1]) == gold)


def stagger(prompts, step, limit, stop):
    """Prefill equally many tokens, teacher-force each remaining prompt before decoding."""
    start = min(map(len, prompts))
    rows = [p[:start] for p in prompts]
    outputs = [[] for _ in prompts]
    done = [False] * len(prompts)
    pos = start
    while not all(done):
        nxt = step(rows)
        rows = []
        for i, t in enumerate(nxt):
            if pos < len(prompts[i]):
                t = prompts[i][pos]
            elif not done[i]:
                if t == 0:
                    done[i] = True
                else:
                    outputs[i].append(t)
                    done[i] = len(outputs[i]) == limit or stop(outputs[i])
            rows.append([t])
        pos += 1
    return outputs


def resume(path, run, indices):
    seen = set()
    if path.exists():
        for line in path.read_bytes().splitlines():
            row = json.loads(line)
            if row["run"] != run or row["i"] in seen or row["i"] not in indices:
                raise ValueError(f"Stale or duplicate prediction in {path}")
            seen.add(row["i"])
    return seen


def requests(task, tok):
    import gen_eval as gen
    import mbpp_eval as mb
    import mac_lm

    def encode(text):
        return tok.encode(text).ids

    if task == "humaneval":
        data = gen.read_jsonl(task, "openai_humaneval", "test-00000-of-00001.jsonl")
        if len(data) != 164:
            raise ValueError("Incomplete HumanEval")
        return [], {i: mac_lm.encode(tok, d["prompt"]) for i, d in enumerate(data)}, data, gen.HE_STOPS
    if task == "mbpp":
        data = gen.read_jsonl(task, "full", "test-00000-of-00001.jsonl")
        shots = {d["task_id"]: d for d in gen.read_jsonl(task, "full", "prompt-00000-of-00001.jsonl")}
        if sorted(d["task_id"] for d in data) != list(range(11, 511)):
            raise ValueError("Incomplete MBPP")
        prefix = "\n\n".join(mb.block(shots[i], shots[i]["code"]) for i in mb.SHOT_IDS) + "\n\n"
        return mac_lm.encode(tok, prefix), {i: encode(mb.block(d)) for i, d in enumerate(data)}, data, mb.STOPS
    data = gen.read_jsonl("gsm8k", "test.jsonl")
    if len(data) != 1319:
        raise ValueError("Incomplete GSM8K")
    if task == "gsm8k":
        shots, test = data[:5], range(5, len(data))
    else:
        shots, test = data[5:10], range(5)
    prefix = "".join(f"Question: {d['question']}\nAnswer: {d['answer']}\n\n" for d in shots)
    return (mac_lm.encode(tok, prefix),
            {i: encode(f"Question: {data[i]['question']}\nAnswer:") for i in test}, data, MATH_STOPS)


def expand_cache(init, size):
    """Prefix tensors are immutable in Ember's decode.session."""
    def expand(t):
        return t.expand(size, *t.shape[1:])
    return {k: tuple(map(expand, v)) if isinstance(v, tuple) else expand(v)
            for k, v in init.items()}


def predict(args, task, model, tok):
    import torch
    import decode
    prefix, prompts, data, stops = requests(task, tok)
    run = sha256(json.dumps([task, RCO, TOK, prefix, prompts, data, stops, LIMITS[task]],
                            sort_keys=True).encode()).hexdigest()
    path = args.out / f"{task}.jsonl"
    seen = resume(path, run, prompts)
    todo = [i for i in list(prompts)[:args.limit] if i not in seen]
    # Produce the published GSM8K subset before extending coverage.
    todo.sort(key=lambda i: (task == "gsm8k" and i >= 105, len(prompts[i])))
    if not todo:
        print(task, "already complete", len(seen))
        return
    start = perf_counter()
    init = decode.prefill(model, prefix) if prefix else {}
    device = next(model.parameters()).device

    def step(rows):
        # Bound prefill activations even for long HumanEval prompts.
        ids = torch.tensor(rows, device=device)
        for chunk in ids.split(max(1, 2048 // len(rows)), 1):
            h, _ = model.hidden(chunk)
        return model.lm_head(h[:, -1]).float().argmax(-1).tolist()

    def stop(ids):
        text = tok.decode(ids)
        return any(s in text for s in stops)

    while todo:
        batch = todo[:args.batch]
        if task == "gsm8k" and batch[0] < 105:
            batch = [i for i in batch if i < 105]
        # A few MBPP prompts contain thousands of tokens. Keep these out
        # of short batches so the entire batch needn't decode their suffix.
        batch = [i for i in batch if len(prompts[i]) <= len(prompts[batch[0]]) + 80]
        del todo[:len(batch)]

        with decode.session(expand_cache(init, len(batch))):
            outputs = stagger([prompts[i] for i in batch], step, LIMITS[task], stop)
        records = []
        for i, ids in zip(batch, outputs, strict=True):
            text = tok.decode(ids)
            row = dict(task=task, i=i, run=run, model=RCO, batch=len(batch), tokens=len(ids))
            if task.startswith("gsm8k"):
                row.update(grade_math(data[i], text))
            else:
                completion = trim(text, stops)
                row.update(task_id=data[i]["task_id"],
                           completion=completion.rstrip() if task == "mbpp" else completion)
                if task == "mbpp":
                    row["no_done"] = "[DONE]" not in text
            records.append(json.dumps(row, allow_nan=False).encode() + b"\n")
        temp = path.with_suffix(".partial")
        temp.write_bytes((path.read_bytes() if path.exists() else b"") + b"".join(records))
        temp.replace(path)
        seen.update(batch)
        print(task, len(seen), "/", len(prompts), round(perf_counter()-start, 1),
              "s, peak GB", round(torch.cuda.max_memory_allocated()/1e9, 2), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", choices=list(LIMITS), nargs="+", default=list(LIMITS))
    parser.add_argument("--batch", type=int, default=48)
    parser.add_argument("--hip", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--data", type=Path, default=ROOT / "benchdata")
    parser.add_argument("--out", type=Path, default=ROOT / "generated")
    args = parser.parse_args()
    if args.batch < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    from ember_eval import file_hash, torch
    from ember_packed import read_model
    from tokenizers import Tokenizer
    torch.set_num_threads(6)
    packed = ROOT / "Ember-2B-LDLQ-rco.safetensors"
    if file_hash(packed) != RCO or file_hash(ROOT / "tokenizer.json") != TOK:
        raise ValueError("Unexpected checkpoint or tokenizer")
    args.out.mkdir(parents=True, exist_ok=True)
    model = read_model(packed).cuda().eval()
    if args.hip:
        import ember_kda_hip
        ember_kda_hip.install()
    tok = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    import gen_eval
    gen_eval.BENCH = str(args.data)
    with torch.inference_mode():
        for task in args.tasks:
            predict(args, task, model, tok)


if __name__ == "__main__":
    main()
