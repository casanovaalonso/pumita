"""Score frozen zero-shot Qwen4 multiple-choice prefixes with one Caldera pack."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from threading import Timer

import numpy as np

from qwen_bf16_encode import atomic_write, digest
from qwen_bf16_metrics import normalized
from qwen_bf16_shards import _unique
from qwen_caldera_eval import WORK, receive, request
from serve_qwen_h64 import SDK_DLLS, evaluation_device, evaluation_environment

VOCAB = 248320
ROW = np.dtype([("pos", "<i8"), ("target", "<i4"), ("lp", "<f4", (VOCAB,))])
CHUNK = 512  # Bound the append-only --ppl-out file to 485 MiB.


@contextmanager
def locked(path):
    with path.open("r+b") as lock:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


@contextmanager
def exclusive():
    """Keep the paired runner's lock order even between its GPU jobs."""
    evaluation_device()
    with locked(WORK/"paired-development/pairs.lock"), locked(WORK/"gpu.lock"):
        yield


def file_identity(paths):
    return [(s.st_ino, s.st_size, s.st_mtime_ns) for s in map(Path.stat, paths)]


def load_items(data, max_context):
    seen, items = set(), []
    for line, raw in enumerate(data.splitlines(), 1):
        item = json.loads(raw, object_pairs_hook=_unique)
        if (not isinstance(item, dict) or set(item) != {"id", "task", "tokens", "choices", "answer"}
                or any(not isinstance(item[k], str) or not item[k].strip() for k in ("id", "task"))
                or item["id"] in seen):
            raise ValueError(f"Invalid or duplicate item on line {line}")
        tokens, choices, answer = item["tokens"], item["choices"], item["answer"]
        # prepare_prompt reserves eight positions in addition to the forced target.
        if (not isinstance(tokens, list) or not 1 <= len(tokens) <= max_context-9
                or not isinstance(choices, list) or len(choices) != 4
                or any(type(t) is not int or not 0 <= t < VOCAB for t in tokens + choices)
                or len(set(choices)) != 4 or (items and choices != items[0]["choices"])
                or type(answer) is not int or not 0 <= answer < 4):
            raise ValueError(f"Invalid prompt, choices or answer on line {line}")
        seen.add(item["id"])
        items.append(item)
    if not items:
        raise ValueError("Empty evaluation input")
    return items


def encode(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":"))+"\n").encode()


def record(item, logprobs, run_hash):
    if (not isinstance(logprobs, list) or len(logprobs) != 4
            or any(type(x) is not float or not math.isfinite(x) or x > 0 for x in logprobs)
            or math.fsum(map(math.exp, logprobs)) > 1+1e-12):
        raise ValueError("Invalid choice log probabilities")
    prediction = logprobs.index(max(logprobs))  # Ties go to the first option.
    row = dict(id=item["id"], task=item["task"], prompt_tokens=len(item["tokens"]),
               choices=item["choices"], answer=item["answer"], logprobs=logprobs,
               prediction=prediction, correct=prediction == item["answer"], run_sha256=run_hash)
    row["row_sha256"] = sha256(encode(row)).hexdigest()
    return row


def resume(stream, items, run_hash):
    count = 0
    stream.seek(0)
    while raw := stream.readline():
        if not raw.endswith(b"\n"):  # Interrupted append. Only complete lines are committed.
            stream.truncate(stream.tell()-len(raw))
            break
        row = json.loads(raw, object_pairs_hook=_unique)
        if (count >= len(items) or not isinstance(row, dict)
                or raw != encode(record(items[count], row.get("logprobs"), run_hash))):
            raise ValueError(f"Invalid checkpoint at item {count}")
        count += 1
    return count


def bounded(proc, call, *args):
    # The existing protocol helpers block on stdout. Kill only this child if
    # loading or a single request stalls, so the GPU lock can be released.
    watchdog = Timer(300, proc.kill)
    watchdog.start()
    try:
        return call(proc, *args)
    finally:
        watchdog.cancel()


def score(proc, path, index, item):
    n = len(item["tokens"])
    # score=N predicts ids[N+1]. The first letter is a fixed dummy target,
    # never part of the prefix. One row supplies all four log probabilities.
    target = item["choices"][0]
    reply = bounded(proc, request, f"GEN 1 score={n-1} score_top=0 ppl_t=1",
                    [*item["tokens"], target])
    done = reply["protocol"]
    if (reply["prompt"] != n or reply["generated"] != 1 or reply["tokens"] != [target]
            or reply["finish"] != "length" or reply["reused"] or len(done) < 17
            or int(done[14]) != n or int(done[16]) != 1):
        raise ValueError(f"Unexpected score reply for {item['id']}: {done}")
    if path.stat().st_size != (index+1)*ROW.itemsize:
        raise ValueError(f"Wrong binary score size for {item['id']}")
    row = np.fromfile(path, dtype=ROW, count=1, offset=index*ROW.itemsize)
    return normalized(row, [n-1], [target])[0, item["choices"]].tolist()


def generation_probe(proc, run_hash):
    from qwen_caldera_eval import EVAL
    data = (WORK/"corpus/eval.i32").read_bytes()
    if sha256(data).hexdigest() != EVAL:
        raise ValueError("Unexpected generation prompts")
    runs = []
    for row in np.frombuffer(data, dtype="<i4").reshape(2048, 256)[:4]:
        r = bounded(proc, request, "GEN 64 temperature=0", row[:128])
        if (r["prompt"] != 128 or r["reused"] or not any(r["tokens"]) or len(r["tokens"]) != r["generated"]
                or not 1 <= r["generated"] <= 64 or not r["decode_ms"] > 0):
            raise ValueError("Invalid generation measurement")
        runs.append(r)
    return dict(run_sha256=run_hash, prompts_sha256=EVAL, runs=runs,
                decode_tps=1000*sum(r["generated"] for r in runs)/sum(r["decode_ms"] for r in runs))


def evaluate_chunk(engine, model, out, max_context, items, stream, run_hash, check_files, probe=None):
    with TemporaryDirectory(dir=out) as scratch, (out/"engine.log").open("ab") as log:
        rows = Path(scratch)/"rows.bin"
        args = [engine, "--serve", "--model", model, "--gpu", "0", "--max-context", str(max_context),
                "--prompt-cache", "0", "--spec", "0", "--ple-io", "direct", "--ppl-out", rows]
        with subprocess.Popen(args, cwd=engine.parents[1], env=evaluation_environment(engine), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=log, text=True, encoding="utf-8", errors="replace", bufsize=1) as proc:
            try:
                ready, _ = bounded(proc, receive, "READY")
                if int(ready[1]) != max_context:
                    raise ValueError(f"Unexpected engine context: {ready}")
                for i, item in enumerate(items):
                    result = record(item, score(proc, rows, i, item), run_hash)
                    if i == len(items)-1:
                        if probe:
                            measurement = generation_probe(proc, run_hash)
                        # Commit the last row only after a clean engine shutdown.
                        tail, _ = proc.communicate("QUIT\n", timeout=60)
                        if proc.returncode or any(s.startswith("ERR") for s in tail.splitlines()):
                            raise RuntimeError(f"Caldera exit {proc.returncode}, see engine.log")
                        if probe:
                            check_files()
                            atomic_write(out/f"generation-{probe}.json", encode(measurement))
                    check_files()
                    stream.write(encode(result))
                    stream.flush()
                    print(item["id"], result["correct"], flush=True)
            finally:
                if proc.poll() is None:
                    proc.kill()


def run(inputs, engine, model, out, *, max_context=512, stop=None, measure=False):
    """Resume one ordered prefix. --stop is an absolute item count for a pilot."""
    inputs, engine, model, out = (path.resolve() for path in (inputs, engine, model, out))
    paths = (inputs, engine, model)
    initial = file_identity(paths)

    def check_files():
        if file_identity(paths) != initial:
            raise ValueError("Input, engine or model changed during scoring")

    data = inputs.read_bytes()
    items = load_items(data, max_context)
    stop = len(items) if stop is None else stop
    if not 1 <= stop <= len(items):
        raise ValueError("Invalid stopping point")
    with exclusive():
        identity = dict(schema=1, sdk=SDK_DLLS, visible=evaluation_device(),
                        engine_sha256=digest(engine), model_sha256=digest(model),
                        inputs_sha256=sha256(data).hexdigest(), max_context=max_context,
                        count=len(items), vocab=VOCAB)
        check_files()
        manifest = encode(identity)
        run_hash = sha256(manifest).hexdigest()
        out.mkdir(parents=True, exist_ok=True)
        run_path, scores, done = out/"run.json", out/"scores.jsonl", out/"complete.json"
        if run_path.exists():
            if run_path.read_bytes() != manifest:
                raise ValueError("Run identity changed")
        elif any(out.iterdir()):
            raise ValueError("Output directory lacks a run identity")
        else:
            atomic_write(run_path, manifest)
        if done.exists() and (not scores.exists() or done.read_bytes() != encode(
                dict(run_sha256=run_hash, scores_sha256=digest(scores), count=len(items)))):
            raise ValueError("Completed run has changed")
        with scores.open("a+b") as stream:
            start = resume(stream, items, run_hash)
            if start > stop:
                raise ValueError("Checkpoint is beyond the requested stopping point")
            for i in range(start, stop, CHUNK):
                evaluate_chunk(engine, model, out, max_context, items[i:min(stop, i+CHUNK)],
                               stream, run_hash, check_files,
                               stop if measure and i+CHUNK >= stop else None)
        if stop == len(items) and not done.exists():
            atomic_write(done, encode(dict(run_sha256=run_hash, scores_sha256=digest(scores), count=stop)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "engine", "model", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--max-context", type=int, default=512)
    parser.add_argument("--stop", type=int, help="Stop after this many items in total")
    run(**vars(parser.parse_args()))
