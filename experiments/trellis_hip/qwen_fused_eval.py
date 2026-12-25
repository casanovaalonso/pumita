"""Separate full-pack Qwen4 H64 experiment. Never merge rounded scores into the control."""
import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np

import qwen_caldera_eval as reader
from qwen_bf16_encode import ROOT, digest
from qwen_bf16_metrics import compare
from qwen_h64_switch import verify_pack

WORK = reader.WORK
ORIGINAL = reader.ENGINE
FORK = ROOT/"build/caldera-fast"
FUSED = FORK/"bin/basalt-fused4.exe"
INDICES = [0, 1, 2, 3, *range(64, 2048, 128)]
LEGS = ("A1", "B1", "B2", "A2")


def parse_routes(buf, tokens):
    """Trace layout: position, T, layers, K, T token IDs, then [layer, T, K] expert IDs."""
    words = np.frombuffer(buf, dtype="<i4")
    result = np.empty((len(tokens), 127, 40, 8), dtype=np.int32)
    cursor = 0
    for window, ids in enumerate(tokens):
        pos = 128
        while pos < 255:
            start, n, layers, k = map(int, words[cursor:cursor+4])
            cursor += 4
            if (start != pos or not 1 <= n <= 255-pos or (layers, k) != (40, 8)
                    or not np.array_equal(words[cursor:cursor+n], ids[pos:pos+n])):
                raise ValueError(f"Unaligned trace at window {window}, position {pos}, got {start} T={n}")
            cursor += n
            stop = cursor + layers*n*k
            result[window,pos-128:pos-128+n] = words[cursor:stop].reshape(layers,n,k).transpose(1,0,2)
            cursor = stop
            pos += n
    if (cursor != words.size or result.min() < 0 or result.max() >= 256
            or (np.diff(np.sort(result, axis=-1), axis=-1) == 0).any()):
        raise ValueError("Bad trace length or invalid expert selection")
    return result


def routing(a, b):
    if a.shape != b.shape or a.ndim != 4 or a.shape[-2:] != (40, 8):
        raise ValueError("Mismatched routing dimensions")
    ordered = np.any(a != b, axis=-1)
    replaced = (~(a[..., :, None] == b[..., None, :]).any(axis=-1)).sum(axis=-1)
    def count(changed, missing):
        return dict(decisions=changed.size, changed_ordered=int(changed.sum()),
                    changed_sets=int(np.count_nonzero(missing)), replaced=int(missing.sum()),
                    overlap=1-float(missing.mean())/8)
    return dict(**count(ordered, replaced), layers=[count(ordered[:,:,l], replaced[:,:,l]) for l in range(40)])


def generations(a, b):
    if len(a) != len(b) or not a:
        raise ValueError("Unpaired continuations")
    pairs = list(zip(a,b))
    return dict(same_streams=sum(x == y for x,y in pairs), streams=len(a),
                matching_tokens=sum(i == j for x,y in pairs for i,j in zip(x,y)),
                positions=sum(max(len(x), len(y)) for x,y in pairs),
                common_prefix=[next((p for p,(i,j) in enumerate(zip(x,y)) if i != j),
                                    min(len(x),len(y))) for x,y in pairs])


def paired_summary(windows):
    delta = np.array([w["nll_candidate"]-w["nll_reference"] for w in windows])
    draws = np.random.default_rng(20261224).choice(delta, size=(10000,len(delta)))
    return dict(relative_ppl=math.expm1(delta.mean()),
                ci95=np.expm1(np.quantile(draws.mean(axis=1), [.025,.975])).tolist())


def write(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def read(path):
    return json.loads(path.read_bytes())


def inputs():
    path = WORK/"corpus/eval.i32"
    if digest(path) != reader.EVAL:
        raise ValueError("Unexpected evaluation data")
    return np.fromfile(path,"<i4").reshape(2048,256)[INDICES]


@contextmanager
def exclusive(boundary):
    import msvcrt
    pairs = WORK/"paired-development"
    with (pairs/"pairs.lock").open("r+b") as p, (WORK/"gpu.lock").open("r+b") as gpu:
        for lock in (p,gpu):
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        reader.evaluation_environment(ORIGINAL)
        if read(pairs/"progress.json")["windows"] != boundary:
            raise ValueError("Unexpected evaluation boundary")
        checks = read(WORK/f"pause-{boundary}.json")
        if len(checks) != boundary//64 or any(digest(pairs/name) != checks[name] for name in
                (f"chunk-{i:04d}.json" for i in range(0,boundary,64))):
            raise ValueError("Invalid checkpoint prefix")
        verify_pack()
        if digest(ORIGINAL) != read(pairs/"chunk-0000.json")["identity"]["engine"]:
            raise ValueError("Control reader changed")
        yield
        verify_pack()


def trace_leg(out, mode, *, timeout_s=600):
    """Read the actual token inputs and ordered expert IDs, separately from ABBA timing."""
    if (isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float))
            or not 0 < timeout_s <= threading.TIMEOUT_MAX):
        raise ValueError(f"Choose a positive --timeout-s up to {threading.TIMEOUT_MAX:g}")
    exe = FORK/f"bin/basalt-trace{mode}run.exe"
    out.mkdir(exist_ok=False)
    rows, routes = out/"rows.bin", out/"routes.bin"
    env = dict(reader.evaluation_environment(exe), BASALT_H64_TRACE_FILE=str(routes))
    args = [exe, "--serve", "--model", reader.MODELS["h64"], "--gpu", "0",
            "--max-context", "512", "--prompt-cache", "0", "--spec", "0",
            "--ple-io", "direct", "--ppl-out", rows]
    tokens = inputs()
    ranges = []
    with (out/"engine.log").open("xb") as log:
        proc = subprocess.Popen(args, cwd=FORK, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=log, text=True, encoding="utf-8", errors="replace", bufsize=1)
        try:
            with reader.deadline(proc, timeout_s, "trace READY"):
                reader.receive(proc, "READY")
            for i, ids in enumerate(tokens):
                start = routes.stat().st_size if routes.exists() else 0
                with reader.deadline(proc, timeout_s, f"trace score {INDICES[i]}"):
                    reply = reader.request(proc, "GEN 1 score=128 score_top=0 ppl_t=16", ids)
                stop = routes.stat().st_size if routes.exists() else 0
                if rows.stat().st_size != (i+1)*reader.WINDOW_BYTES or reply["reused"]:
                    raise ValueError("Unexpected score request")
                ranges.append([start, stop])
                print("route", mode, INDICES[i], start, stop, flush=True)
                if i == 0 and stop == start:
                    raise ValueError("The diagnostic engine did not record resident routes")
            if proc.poll() is None:
                with reader.deadline(proc, min(45, timeout_s), "trace QUIT"):
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.wait()
        finally:
            failure = sys.exception()
            try:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=10)
            finally:
                for stream in (proc.stdin, proc.stdout):
                    try:
                        stream.close()
                    except OSError:
                        if failure is None:
                            raise
    if proc.returncode:
        raise RuntimeError(f"Trace engine exit {proc.returncode}")
    write(out/"run.json", dict(indices=INDICES, engine=digest(exe), ranges=ranges, rows=digest(rows),
                               routes=digest(routes), eval_sha256=reader.EVAL))


def run(out, stage, boundary, *, timeout_s=600):
    with exclusive(boundary):
        out.mkdir(exist_ok=True)
        if stage == "timing":
            for label in LEGS:
                reader.ENGINE = ORIGINAL if label.startswith("A") else FUSED
                reader.FORK = reader.ENGINE.parents[1]
                print("Starting", label, digest(reader.ENGINE), flush=True)
                reader.run("h64", out/label, 0, 4, True, timeout_s=timeout_s)
        else:
            trace_leg(out/stage, int(stage[-1]), timeout_s=timeout_s)


def report(out):
    data = inputs()
    runs = [read(out/label/"run.json") for label in LEGS]
    for label, run in zip(LEGS,runs):
        if (run["engine_sha256"] != digest(ORIGINAL if label.startswith("A") else FUSED)
                or run["eval_sha256"] != reader.EVAL or len(run["scores"]) != 4
                or len(run["generation"]) != 4 or any(g["generated"] != len(g["tokens"])
                    or g["prompt"] != 128 or g["reused"] or g["generated"] != 64
                    or g["finish"] != "length" for g in run["generation"])):
            raise ValueError(f"Invalid leg {label}")
    def continuations(r):
        return [g["tokens"] for g in r["generation"]]
    rates = {}
    for key, i, j in (("original",0,3),("fused",1,2)):
        gen = runs[i]["generation"]+runs[j]["generation"]
        if any(runs[l]["peaks"].get("counter_errors") for l in (i,j)):
            raise ValueError(f"Unreliable memory counters: {key}")
        rates[key] = dict(decode_tps=1000*sum(g["generated"] for g in gen)/sum(g["decode_ms"] for g in gen),
                          prefill_tps=1000*sum(g["prompt"] for g in gen)/sum(g["prefill_ms"] for g in gen),
                          scoring_s=sum(runs[i]["scores"]+runs[j]["scores"])/2,
                          dedicated_bytes=max(runs[l]["peaks"]["Dedicated"] for l in (i,j)))
        if (continuations(runs[i]) != continuations(runs[j])
                or digest(out/LEGS[i]/"rows.bin") != digest(out/LEGS[j]/"rows.bin")):
            raise ValueError(f"Non-repeatable results: {key}")
    ids = []
    for mode, label in ((0,"A1"),(4,"B1")):
        folder = out/f"trace{mode}"
        record = read(folder/"run.json")
        raw = (folder/"routes.bin").read_bytes()
        spans = record["ranges"]
        if (len(spans) != len(data) or spans[-1][1] != len(raw) or any(
                start != (spans[i-1][1] if i else 0) or end <= start for i,(start,end) in enumerate(spans))):
            raise ValueError("Invalid trace boundaries")
        if (record["indices"] != INDICES or len(record["ranges"]) != len(INDICES)
                or record["rows"] != digest(folder/"rows.bin")
                or record["routes"] != digest(folder/"routes.bin")
                or record["engine"] != digest(FORK/f"bin/basalt-trace{mode}run.exe")
                or record["eval_sha256"] != reader.EVAL):
            raise ValueError("Mismatched trace provenance")
        with (folder/"rows.bin").open("rb") as traced, (out/label/"rows.bin").open("rb") as timed:
            for _ in range(4):
                if traced.read(reader.WINDOW_BYTES) != timed.read(reader.WINDOW_BYTES):
                    raise ValueError(f"Instrumentation changed {label} scores")
        ids.append(np.concatenate([parse_routes(raw[start:end], data[n:n+1])
                                   for n,(start,end) in enumerate(record["ranges"])]))
    quality = compare(out/"trace0/rows.bin", out/"trace4/rows.bin", data)
    summary = dict(indices=INDICES, rates=rates, generation=generations(*map(continuations, runs[:2])),
                   routes=routing(*ids), quality=quality, paired=paired_summary(quality["windows"]),
                   additional_windows=paired_summary(quality["windows"][4:]))
    write(out/"results.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("quality","routes")}))
    for obj, skip in ((summary["routes"],"layers"),(quality,"windows")):
        print(json.dumps({k:v for k,v in obj.items() if k != skip}))


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT/"tools"))
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("timing","trace0","trace4","report"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--boundary", type=int, required=True)
    p.add_argument("--timeout-s", type=float, default=600, help="Deadline for each engine protocol phase")
    a = p.parse_args()
    if a.stage == "report":
        report(a.out.resolve())
    else:
        run(a.out.resolve(), a.stage, a.boundary, timeout_s=a.timeout_s)
